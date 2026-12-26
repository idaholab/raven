# Copyright 2017 Battelle Energy Alliance, LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
  Shared functionality for multi-objective genetic algorithms.
"""

from copy import deepcopy

import numpy as np
import xarray as xr

from ..utils import mathUtils, frontUtils, randomUtils, InputData, InputTypes
from ..utils.gaUtils import datasetToDataArray
from .GeneticAlgorithm import GeneticAlgorithm
from .constraintHandling.constraintHandling import constraintHandling
from .rankingHandlers.rankingHandlers import returnInstance as rankingHandlerReturnInstance


class MultiObjectiveGeneticAlgorithm(GeneticAlgorithm):
  """Shared functionality for multi-objective genetic algorithms."""

  # Registry of concrete multi-objective algorithms keyed by the input 'type' value
  # (e.g. 'NSGA-II' -> NSGAII). Populated by Optimizers.Factory. Selecting the algorithm
  # via <MultiObjectiveGeneticAlgorithm type="..."> keeps every concrete algorithm a
  # subclass of this base. Adding one (e.g. NSGA-III) takes the subclass, its registration here, its
  # nodes in developer_tools/XSDSchemas/Optimizers.xsd, and its section in
  # doc/user_manual/generated/generateOptimizerDoc.py (then regenerate optimizer.tex).
  knownAlgorithms = {}

  @classmethod
  def registerAlgorithm(cls, name, algorithmClass):
    """
      Register a concrete multi-objective GA algorithm under its input 'type' name.
      @ In, name, str, value used in <MultiObjectiveGeneticAlgorithm type="...">
      @ In, algorithmClass, class, MultiObjectiveGeneticAlgorithm subclass implementing the algorithm
      @ Out, None
    """
    cls.knownAlgorithms[name] = algorithmClass

  convergenceOptions = dict(GeneticAlgorithm.convergenceOptions, **{
      'spread': r""" provides the maximum allowable value of Deb's spread metric ($\Delta$, Deb et al. 2002) of the
                        rank-1 front, which measures how unevenly its points are spaced along the front (0 means
                        perfectly uniform). The true Pareto extremes are unknown during a run, so the end-point
                        terms $d_f$ and $d_l$ are taken as zero. Defined for two objectives only. Once $\Delta$
                        drops below this value the algorithm is considered converged. \default{0.5}""",
      'spacing': r""" provides the maximum allowable value of Schott's spacing metric (Schott 1995): the standard
                        deviation of the L1 nearest-neighbour distances among rank-1 solutions. It is in the units
                        of the objectives, so choose the threshold for their scale. Lower values indicate a uniform
                        distribution and trigger convergence. \default{0.5}""",
      'maxSpread': r""" sets the relative-change tolerance for the maximum spread (Euclidean range of objectives)
                        observed between successive Pareto fronts. Convergence occurs once the change is below this value.""",
      'rank1Ratio': r""" specifies the minimum proportion of the population that must belong to the first
                        non-dominated front to declare convergence. The ratio must remain above the provided
                        value for several successive generations.""",
      'hypervolume': r""" sets the relative-change tolerance for the Pareto-front hypervolume indicator
                        between successive generations. The hypervolume is measured in RAVEN's internal
                        minimization space against a common nadir-based reference point (offset by a positive
                        margin so it is valid for zero or negative objectives); convergence is declared once
                        the relative change in hypervolume falls below the provided value. The hypervolume is
                        computed exactly, at a cost that grows exponentially with the number of objectives; it is
                        fast for up to four objectives, but with five or more each generation can take seconds,
                        so another criterion is recommended there."""})

  def __init__(self):
    """
    Constructor. Initializes the multi-objective bookkeeping attributes used across
    generations:
      self.popRanks, xr.DataArray or None, non-dominated sorting rank per population member.
      self.popCrowdingDist, xr.DataArray or None, crowding distance per population member.
      self.multiBestPoint, dict or None, rank-1 optimal decision points keyed by variable.
      self.multiBestFitVals, xr.Dataset or None, fitness values for the rank-1 survivors.
      self.multiBestMinObjVals, np.ndarray or None, minimization-space objective values of the rank-1 front.
      self.multiBestConstraintVals, xr.DataArray or None, constraint values for the rank-1 front.
      self.multiBestRank, np.ndarray or None, ranks of the retained best (rank-1) points.
      self.multiBestCD, np.ndarray or None, crowding distances of the retained best points.
      self.multiBestOutputs, dict or None, cached non-decision/non-objective outputs for the best points.
      self._populationCache, dict, maps a chromosome key (tuple) to a LIST (queue) of that
        chromosome's evaluated-output dicts -- one per individual sharing that chromosome, so
        duplicate chromosomes don't collide (see _cacheEvaluations).
    @ Out, None.
    """
    super().__init__()
    self._multiObjectiveAlgorithm = 'NSGA-II'       # concrete algorithm variant (see <... type="...">)
    self._crowdingNormalization = 'front'           # 'front' or 'population' normalization for crowding distance
    self._paretoArchiveEnabled = False              # if True, accumulate non-dominated solutions across generations
    self._paretoArchiveMaxSize = None               # optional cap on archive size (None = unbounded)
    self._paretoArchive = None                      # accumulated archive records (dict), see _mergeIntoParetoArchive
    self._constraintEpsilon = 0.0                    # epsilon-constrained dominance relaxation (0.0 = strict)
    self._adaptiveMutation = False                   # if True, anneal mutation probability over generations
    self._adaptiveMutationFinal = None               # final mutation probability (None = 1/nVariables)
    self._stochasticRanking = False                  # if True, stochastically rank by objectives only (Runarsson & Yao)
    self._stochasticRankingPf = 0.45                 # probability of objective-only ranking per generation
    self._rankingAlgorithmType = 'constrainedDomination'  # ranking-handler operator (see <rankingAlgorithm>); default = Deb-2002
    self._rankingAlgorithmInstance = None            # resolved ranking-handler function (set in handleInput)
    self.popRanks = None                             # non-dominated-sorting rank per individual in the current population
    self.popCrowdingDist = None                      # crowding distance per individual in the current population
    self.multiBestPoint = None                       # rank-1 archive: decision variables of the non-dominated set
    self.multiBestFitVals = None                     # rank-1 archive: fitness values of the non-dominated set
    self.multiBestMinObjVals = None                  # rank-1 archive: minimization-space objective values of the non-dominated set
    self.multiBestConstraintVals = None              # rank-1 archive: constraint values of the non-dominated set
    self.multiBestRank = None                        # rank-1 archive: ranks (all ones) of the non-dominated set
    self.multiBestCD = None                          # rank-1 archive: crowding distances of the non-dominated set
    self.multiBestOutputs = None                     # rank-1 archive: model output values of the non-dominated set
    self._populationCache = {}                       # memo of evaluated chromosomes keyed by decision vector (avoids re-evaluation)

  def flush(self):
    """
    flush method.
    @ Out, None.
    """
    super().flush()
    self._paretoArchive = None
    self.popRanks = None
    self.popCrowdingDist = None
    self.multiBestPoint = None
    self.multiBestFitVals = None
    self.multiBestMinObjVals = None
    self.multiBestConstraintVals = None
    self.multiBestRank = None
    self.multiBestCD = None
    self.multiBestOutputs = None
    self._populationCache = {}

  def _getCheckpointState(self):
    """
      Returns multi-objective GA runtime state merged with the base GA + RavenSampled state.
      Extends the single-objective base with the non-dominated-sorting bookkeeping
      (ranks, crowding distances), the rank-1 archive (multiBest*), and the multi-objective
      convergence metrics (ahdp/ahd/hdsm).
      @ In, None
      @ Out, state, dict, serializable optimizer runtime state
    """
    state = GeneticAlgorithm._getCheckpointState(self)
    state.update({
      'popRanks':                getattr(self, 'popRanks', None),
      'popCrowdingDist':         getattr(self, 'popCrowdingDist', None),
      'multiBestPoint':          getattr(self, 'multiBestPoint', None),
      'multiBestFitVals':        getattr(self, 'multiBestFitVals', None),
      'multiBestMinObjVals':     getattr(self, 'multiBestMinObjVals', None),
      'multiBestConstraintVals': getattr(self, 'multiBestConstraintVals', None),
      'multiBestRank':           getattr(self, 'multiBestRank', None),
      'multiBestCD':             getattr(self, 'multiBestCD', None),
      'ahdp':                    getattr(self, 'ahdp', np.nan),
      'ahd':                     getattr(self, 'ahd', np.nan),
      'hdsm':                    getattr(self, 'hdsm', np.nan),
    })
    return state

  def _restoreCheckpointState(self, state):
    """
      Restores multi-objective GA runtime state, delegating base GA + RavenSampled state to super().
      @ In, state, dict, state dict previously produced by _getCheckpointState
      @ Out, None
    """
    GeneticAlgorithm._restoreCheckpointState(self, state)
    self.popRanks                = state.get('popRanks')
    self.popCrowdingDist         = state.get('popCrowdingDist')
    self.multiBestPoint          = state.get('multiBestPoint')
    self.multiBestFitVals        = state.get('multiBestFitVals')
    self.multiBestMinObjVals     = state.get('multiBestMinObjVals')
    self.multiBestConstraintVals = state.get('multiBestConstraintVals')
    self.multiBestRank           = state.get('multiBestRank')
    self.multiBestCD             = state.get('multiBestCD')
    self.ahdp                    = state.get('ahdp', np.nan)
    self.ahd                     = state.get('ahd', np.nan)
    self.hdsm                    = state.get('hdsm', np.nan)

  @classmethod
  def getInputSpecification(cls):
    """
    Build and return the input specification for the multi-objective genetic algorithm,
    extending the base GeneticAlgorithm specification with multi-objective descriptions.
    @ In, cls, the class for which the input specification is being generated.
    @ Out, specs, InputData.ParameterInput, input specification for MultiObjectiveGeneticAlgorithm.
    """
    specs = super(MultiObjectiveGeneticAlgorithm, cls).getInputSpecification()
    specs.name = 'MultiObjectiveGeneticAlgorithm'
    specs.description = r"""The \xmlNode{MultiObjectiveGeneticAlgorithm} augments \xmlNode{GeneticAlgorithm} with the
                            operators required to evolve Pareto-optimal populations. It enables non-dominated sorting,
                            crowding-distance survivor selection, and multi-objective convergence metrics that are shared
                            by concrete algorithms selected through the \xmlAttr{type} attribute: \xmlString{NSGA-II}
                            (the default) and \xmlString{NSGA-III}. The options below are common to every algorithm; the
                            nodes that only one algorithm reads are listed in that algorithm's subsection.\\

                            Internally, objectives declared as \texttt{max} are multiplied by -1 before Pareto ranking, crowding-distance
                            calculation and convergence checks (\texttt{minObjVals}); exported objective values use the requested convention.
                            Survivor selection must be \textit{rankNcrowdingBased}. NSGA-II mates by \textit{tournamentSelection}
                            (the crowded-comparison tournament); NSGA-III always mates by \textit{randomMating}."""
    specs.addParam('type', param_type=InputTypes.makeEnumType('multiObjectiveGA', 'multiObjectiveGAType',
        list(cls.knownAlgorithms.keys()) or ['NSGA-II']), required=False, default='NSGA-II',
        descr=r"""selects the concrete multi-objective genetic algorithm to run: \xmlString{NSGA-II}
                  (Non-dominated Sorting Genetic Algorithm II, Deb et al. 2002) or \xmlString{NSGA-III}
                  (reference-point NSGA-III, Deb and Jain 2014). Defaults to \xmlString{NSGA-II}.""")
    objective = specs.getSub('objective')
    if objective is not None:
      objective.description = r"""List the objective variables that jointly define the Pareto front. Two or more
                                  objectives are required when using a multi-objective genetic algorithm."""
    crowdingDistanceNormalization = InputData.parameterInputFactory('crowdingDistanceNormalization', strictMode=True,
        contentType=InputTypes.makeEnumType('crowdingDistanceNormalization', 'cdNormType', ['front', 'population']),
        descr=r"""selects how objective gaps are normalized when computing the NSGA-II crowding distance.
                  \textit{front} (default) normalizes each objective by the range observed within each
                  non-dominated front, the classic Deb et al. (2002) formulation. \textit{population}
                  normalizes by the range of each objective over the whole combined population, so crowding
                  distances are comparable across fronts and generations; this can improve diversity
                  preservation on problems whose objectives differ greatly in scale.""",
        default='front')
    specs.addSub(crowdingDistanceNormalization)
    paretoArchive = InputData.parameterInputFactory('paretoArchive', strictMode=True,
        contentType=InputTypes.BoolType,
        descr=r"""if True, maintain an external archive of the non-dominated (rank-1) solutions found
                  across all generations and report it as the final Pareto front. NSGA-II's elitist
                  (mu+lambda) survivor selection already protects the rank-1 front between consecutive
                  generations, but an archive additionally guarantees that the best front ever found is
                  reported even if a later generation drops a previously discovered point. Defaults to
                  False (only the final generation's rank-1 front is reported).""",
        default=False)
    paretoArchive.addParam('maxSize', InputTypes.IntegerType, required=False,
        descr=r"""optional cap on the number of solutions retained in the archive. When the archive
                  exceeds this size the most crowded solutions are removed first (boundary solutions are
                  always kept). If omitted the archive is unbounded.""")
    specs.addSub(paretoArchive)
    constraintEpsilon = InputData.parameterInputFactory('constraintEpsilon', strictMode=True,
        contentType=InputTypes.FloatType,
        descr=r"""enables epsilon-constrained dominance (Takahama \& Sato) in the non-dominated sorting:
                  solutions whose total constraint violation does not exceed this value are treated as
                  feasible and therefore compete on objectives rather than being strictly dominated by
                  fully feasible solutions. This relaxation can improve exploration along active
                  constraint boundaries. Defaults to 0.0 (strict Deb constrained dominance).""",
        default=0.0)
    specs.addSub(constraintEpsilon)
    adaptiveMutation = InputData.parameterInputFactory('adaptiveMutation', strictMode=True,
        contentType=InputTypes.BoolType,
        descr=r"""if True, anneal the mutation probability linearly across the generation budget, from the
                  configured \xmlNode{mutationProb} (initial, exploratory) down to the \xmlAttr{final}
                  value (late, exploitative). This favors broad exploration early and fine refinement of
                  the Pareto front late. Defaults to False (constant \xmlNode{mutationProb}).""",
        default=False)
    adaptiveMutation.addParam('final', InputTypes.FloatType, required=False,
        descr=r"""the mutation probability reached at the final generation when \xmlNode{adaptiveMutation}
                  is True. If omitted it defaults to 1/(number of decision variables), the customary
                  per-gene NSGA-II mutation rate.""")
    specs.addSub(adaptiveMutation)
    stochasticRanking = InputData.parameterInputFactory('stochasticRanking', strictMode=True,
        contentType=InputTypes.BoolType,
        descr=r"""if True, use stochastic ranking (Runarsson \& Yao) for constraint handling: each
                  generation the non-dominated sort is performed by objectives only (ignoring
                  constraints) with probability \xmlAttr{pf}, and by Deb constrained dominance otherwise.
                  This stochastically balances objective progress against feasibility and can keep the
                  strict feasible-first rule from stalling exploration near active constraints. Defaults
                  to False.""",
        default=False)
    stochasticRanking.addParam('pf', InputTypes.FloatType, required=False,
        descr=r"""probability of ranking by objectives only (ignoring constraints) in a given generation
                  when \xmlNode{stochasticRanking} is enabled. Defaults to 0.45 (the Runarsson \& Yao
                  recommended value); values below 0.5 favor feasibility on average.""")
    specs.addSub(stochasticRanking)
    rankingAlgorithm = InputData.parameterInputFactory('rankingAlgorithm', strictMode=True,
        contentType=InputTypes.StringType,
        descr=r"""selects the ranking handler that turns objectives (and constraints or a scalar
                  fitness) into non-dominated front ranks -- the survival criterion of the
                  multi-objective GA. This is a mix-and-match operator: new ranking policies can be
                  added without changing the algorithm. The optional \xmlAttr{type} attribute chooses
                  the policy; if the node is omitted the default \textit{constrainedDomination} is
                  used. Leave it unset unless you want a different constraint-handling policy.
                  The node is a child of \xmlNode{MultiObjectiveGeneticAlgorithm}, next to
                  \xmlNode{GAparams}, e.g. \xmlString{<rankingAlgorithm type="feasibleFirstPenalty"/>}.
                  Note: earlier RAVEN versions ranked multi-objective runs on the per-objective
                  fitness values (penalized), not by constrained domination; \textit{feasibleFirstPenalty}
                  is the closest match to that older behavior, but results are not identical.""")
    rankingAlgorithm.addParam('type',
        InputTypes.makeEnumType('rankingAlgorithm', 'rankingAlgorithmType',
                                ['constrainedDomination', 'feasibleFirstPenalty',
                                 'epsilonConstrained', 'stochasticRanking']),
        False,
        descr=r"""the ranking policy. Options:
                  \begin{itemize}
                    \item \textit{constrainedDomination} (default) -- Deb et al. (2002) constrained
                          non-dominated sorting: feasible solutions dominate infeasible ones, two
                          infeasible solutions are ordered by total constraint violation, and two
                          feasible solutions by ordinary Pareto dominance. This is faithful NSGA-II and
                          uses no scalar fitness; any \xmlNode{fitness} node is diagnostic-only.
                    \item \textit{feasibleFirstPenalty} -- Deb (2000) parameter-less penalty ranked as a
                          scalar fitness, provided for comparison against constrained domination. This
                          mode REQUIRES a \xmlNode{fitness} node, whose scalar it ranks.
                    \item \textit{epsilonConstrained} -- Takahama \& Sato epsilon-constrained relaxation
                          of constrained domination; the tolerance comes from \xmlNode{constraintEpsilon}.
                    \item \textit{stochasticRanking} -- Runarsson \& Yao; controlled by
                          \xmlNode{stochasticRanking} and its \xmlAttr{pf}.
                  \end{itemize}""")
    specs.addSub(rankingAlgorithm)
    return specs

  @classmethod
  def getSolutionExportVariableNames(cls):
    """
    getSolutionExportVariableNames method.
    @ Out, None.
    """
    names = super(MultiObjectiveGeneticAlgorithm, cls).getSolutionExportVariableNames()
    names['rank'] = 'Non-dominated sorting rank for each survivor in the population.'
    names['CD'] = 'Crowding distance used to preserve solution diversity within a front.'
    return names

  def _formatSolutionExportVariableNames(self, acceptable):
    """
    _formatSolutionExportVariableNames method.
    @ In, acceptable, set(str), candidate variable names allowed for solution export.
    @ Out, acceptable, set(str), updated acceptable solution export names.
    """
    acceptable = super()._formatSolutionExportVariableNames(acceptable)
    extras = set()
    extraVars = set(self.dependentSample.keys())
    if hasattr(self, '_targetEvaluation') and self._targetEvaluation is not None:
      extraVars.update(self._targetEvaluation.getVars('output'))
    if hasattr(self, '_solutionExport') and self._solutionExport is not None:
      outputs = self._solutionExport.getVars('output') or []
      for name in outputs:
        if not isinstance(name, str):
          continue
        if name.startswith('FitnessEvaluation_'):
          extras.add(name)
          base = name[len('FitnessEvaluation_'):]
          if base and not base.startswith('FitnessEvaluation_'):
            extraVars.add(base)
        else:
          extraVars.add(name)
    for var in extraVars:
      if isinstance(var, str) and not var.startswith('FitnessEvaluation_'):
        extras.add(f'FitnessEvaluation_{var}')
    acceptable.update(extras)
    return acceptable

  def _normalizeKeyComponent(self, value):
    """
      Convert a decision-variable value into a hashable, comparable token. The incoming
      ``value`` may be an xr.DataArray, xr.Dataset, numpy array, or python scalar (bytes,
      str, bool, integer, or float); the first scalar element is extracted and coerced to
      a stable bool/int/str token or a float rounded to 12 decimals so that chromosomes
      can be compared and used as dictionary keys regardless of source container type.
      @ In, value, object, raw value extracted from an evaluation
      @ Out, normalized, object, comparable representation (bool, int, str, or rounded float)
    """
    if isinstance(value, (xr.DataArray, xr.Dataset)):
      array = np.asarray(value.values)
    else:
      array = np.asarray(value)
    if array.size == 0:
      return None
    scalar = array.flatten()[0]
    if isinstance(scalar, (bytes, str)):
      return str(scalar)
    if isinstance(scalar, (np.bool_, bool)):
      return bool(scalar)
    if isinstance(scalar, (np.integer, int)):
      return int(scalar)
    try:
      floatVal = float(scalar)
    except (TypeError, ValueError):
      return str(scalar)
    if np.isnan(floatVal):
      return 'nan'
    return round(floatVal, 12)

  def _buildChromosomeKey(self, geneValues):
    """
      Build a stable key identifying a chromosome from its decision-variable values.
      Callers normalize the various RAVEN containers (xr.Dataset, xr.DataArray) to a plain
      dict first via _sampleToEntry / _chromosomeDictFromPopulation, so this method handles
      a single representation.
      @ In, geneValues, dict, mapping decision-variable name -> value
      @ Out, key, tuple, identifying key or None if any decision variable is missing
    """
    genes = list(self.toBeSampled.keys())
    if not genes:
      return None
    key = []
    for var in genes:
      if var not in geneValues:
        return None
      normalized = self._normalizeKeyComponent(geneValues[var])
      if normalized is None:
        return None
      key.append(normalized)
    return tuple(key)

  def _sampleToEntry(self, sample):
    """
      Convert an xr.Dataset sample to a plain dictionary of outputs.
      @ In, sample, xr.Dataset, slice corresponding to a single chromosome evaluation
      @ Out, entry, dict, mapping variable names to numpy/python scalars or arrays
    """
    entry = {}
    for name, dataArray in sample.data_vars.items():
      arr = np.asarray(dataArray.values)
      if arr.ndim == 0:
        entry[name] = arr.item()
      else:
        entry[name] = arr.copy()
    return entry

  def _cacheEvaluations(self, dataset):
    """
      Store raw evaluation outputs so survivors keep full data across generations. Appends to a
      per-chromosome QUEUE rather than overwriting one dict entry, so individuals that share an
      identical chromosome but have distinct stochastic outputs don't collide on the last one cached.
      @ In, dataset, xr.Dataset, collection of evaluated chromosomes for this batch
      @ Out, None
    """
    if not isinstance(dataset, xr.Dataset):
      return
    sampleDim = 'RAVEN_sample_ID'
    if sampleDim not in dataset.dims:
      return
    if self._populationCache is None:
      self._populationCache = {}
    count = dataset.sizes.get(sampleDim, 0)
    for idx in range(count):
      sample = dataset.isel({sampleDim: idx})
      entry = self._sampleToEntry(sample)
      key = self._buildChromosomeKey(entry)
      if key is None:
        continue
      self._populationCache.setdefault(key, []).append(entry)

  def _prunePopulationCache(self):
    """
      Keep only the cached outputs actually needed by the current population; without pruning the
      cache grows with every evaluated chromosome of the run. Keeps up to as many queued entries
      per chromosome key as that chromosome occurs in the current population, trimming only the
      excess rather than collapsing duplicates to one.
      @ In, None
      @ Out, None
    """
    if not self._populationCache or self.population is None:
      return
    neededCounts = {}
    for index in range(self.population.sizes.get('chromosome', 0)):
      key = self._buildChromosomeKey(self._chromosomeDictFromPopulation(self.population, index))
      if key is not None:
        neededCounts[key] = neededCounts.get(key, 0) + 1
    self._populationCache = {
        key: entries[:neededCounts[key]]
        for key, entries in self._populationCache.items() if key in neededCounts}

  def _retrieveCachedOutputs(self, geneValues, dataset=None):
    """
      Fetch cached outputs for the given chromosome, optionally falling back to a dataset search.
      Claims (pops) one queued entry per call when multiple are queued, so individuals sharing a
      chromosome each get a distinct evaluation instead of all reading back the same one.
      @ In, geneValues, dict, decision-variable values identifying the chromosome
      @ In, dataset, xr.Dataset or None, optional search space for fallback matching
      @ Out, outputs, dict, cached outputs (may be empty)
    """
    key = self._buildChromosomeKey(geneValues)
    if key is None:
      return {}
    if self._populationCache is None:
      self._populationCache = {}
    queue = self._populationCache.get(key)
    if not queue and isinstance(dataset, xr.Dataset):
      sampleDim = 'RAVEN_sample_ID'
      if sampleDim in dataset.dims:
        count = dataset.sizes.get(sampleDim, 0)
        for idx in range(count):
          entry = self._sampleToEntry(dataset.isel({sampleDim: idx}))
          if self._buildChromosomeKey(entry) == key:
            queue = self._populationCache.setdefault(key, [])
            queue.append(entry)
            break
    if not queue:
      return {}
    # Peek (don't pop) when only one entry remains, so a carried-over parent looked up across
    # many generations keeps returning its own entry instead of being exhausted after one call.
    cached = queue.pop(0) if len(queue) > 1 else queue[0]
    return {var: (val.copy() if isinstance(val, np.ndarray) else val) for var, val in cached.items()}

  def _chromosomeDictFromPopulation(self, population, index):
    """
      Extract decision variables for a specific chromosome index from various containers.
      @ In, population, xr.DataArray or dict, storage of chromosomes
      @ In, index, int, chromosome position to extract
      @ Out, chromo, dict, mapping decision variable -> value
    """
    chromo = {}
    genes = list(self.toBeSampled.keys())
    if isinstance(population, xr.DataArray):
      chromoSlice = population.isel(chromosome=index)
      for var in genes:
        try:
          if 'Gene' in chromoSlice.coords and var in chromoSlice.coords['Gene'].values:
            val = chromoSlice.sel(Gene=var).values
          else:
            val = chromoSlice.loc[var].values
        except Exception:
          continue
        arr = np.asarray(val)
        if arr.size == 0:
          continue
        chromo[var] = arr.flatten()[0]
    elif isinstance(population, dict):
      for var in genes:
        if var not in population:
          continue
        arr = np.asarray(population[var])
        if arr.size <= index:
          continue
        chromo[var] = arr.flatten()[index]
    return chromo

  def _collectOutputsForPopulation(self, population, count, dataset=None):
    """
      Gather cached outputs for a collection of chromosomes.
      @ In, population, xr.DataArray or dict, survivor representation
      @ In, count, int, number of chromosomes to extract
      @ In, dataset, xr.Dataset or None, fallback data source for matching
      @ Out, outputs, dict(str -> list), collected outputs per requested variable. Each
        appended entry (``value`` below) is either a python scalar (when the cached output
        is a size-1 numpy array or already scalar) or a copied numpy.ndarray (for vector
        outputs); missing outputs are recorded as numpy.nan.
    """
    if count <= 0 or not hasattr(self, '_solutionExport') or self._solutionExport is None:
      return {}
    exportOutputs = self._solutionExport.getVars('output')
    if not exportOutputs:
      return {}
    # Reserved solution-export bookkeeping variables (acceptance status, reject reason,
    # iteration counters, GA per-row metrics) are stamped by the export machinery in
    # _updateSolutionExport, not produced by the model. They are never cached model
    # outputs, so pulling them here would record np.nan and then clobber the correct
    # 'accepted' status ('final'/'accepted'/'first') when this dict is merged back into
    # the export realization. Exclude them explicitly.
    reservedMeta = {'trajID', 'iteration', 'accepted', 'rejectReason', 'modelRuns',
                    'rank', 'CD', 'age', 'batchId', 'fitness'}
    exportOutputs = [var for var in exportOutputs
                     if var not in self.toBeSampled
                     and var not in self._objectiveVar
                     and var not in reservedMeta]
    if not exportOutputs:
      return {}
    collected = {var: [] for var in exportOutputs}
    for idx in range(count):
      chromo = self._chromosomeDictFromPopulation(population, idx)
      cached = self._retrieveCachedOutputs(chromo, dataset=dataset)
      for var in exportOutputs:
        value = cached.get(var, np.nan)
        if isinstance(value, np.ndarray):
          if value.size == 1:
            value = value.item()
          else:
            value = value.copy()
        collected[var].append(value)
    return collected

  def _canBeMultiObjective(self):
    """
      Multi-objective genetic algorithms accept more than one objective.
      @ In, None
      @ Out, canBeMultiObjective, bool, True
    """
    return True

  def handleInput(self, paramInput):
    """
    handleInput method.
    @ In, paramInput, InputData.ParameterInput, input specification for this optimizer.
    @ Out, None.
    """
    super().handleInput(paramInput)
    # concrete algorithm variant selected via <MultiObjectiveGeneticAlgorithm type="..."> (default NSGA-II)
    self._multiObjectiveAlgorithm = paramInput.parameterValues.get('type', 'NSGA-II')
    if not self._isMultiObjective:
      self.raiseAnError(IOError, 'At least two objectives are required for a multi-objective genetic algorithm.')
    # <parentSelection> and <survivorSelection> are checked by each algorithm (NSGAII / NSGAIII.handleInput):
    # NSGA-II needs the crowded tournament and rank-and-crowding survival, NSGA-III mates at random and
    # survives by reference points, so the two algorithms accept different settings.
    if 'hypervolume' in self._convergenceCriteria and len(self._objectiveVar) >= 5:
      # exact hypervolume (HSO) is exponential in the number of objectives: say so before the run starts
      self.raiseAWarning(f'The hypervolume convergence check is exact but its cost grows exponentially with the '
                         f'number of objectives ({len(self._objectiveVar)} here): each generation may take '
                         'seconds or more (about 8 s for 100 rank-1 points with 5 objectives). Consider the '
                         'rank1Ratio, maxSpread or AHDp criteria instead.')
    if 'spread' in self._convergenceCriteria and len(self._objectiveVar) != 2:
      self.raiseAnError(IOError, f'The <spread> convergence criterion (Deb\'s spread) is defined for two objectives, '
                        f'but {len(self._objectiveVar)} are given. Use <hypervolume>, <spacing> or <AHDp> instead.')
    crowdingNormNode = paramInput.findFirst('crowdingDistanceNormalization')
    if crowdingNormNode is not None:
      self._crowdingNormalization = crowdingNormNode.value
    paretoArchiveNode = paramInput.findFirst('paretoArchive')
    if paretoArchiveNode is not None:
      self._paretoArchiveEnabled = paretoArchiveNode.value
      self._paretoArchiveMaxSize = paretoArchiveNode.parameterValues.get('maxSize', None)
    constraintEpsilonNode = paramInput.findFirst('constraintEpsilon')
    if constraintEpsilonNode is not None:
      self._constraintEpsilon = constraintEpsilonNode.value
    adaptiveMutationNode = paramInput.findFirst('adaptiveMutation')
    if adaptiveMutationNode is not None:
      self._adaptiveMutation = adaptiveMutationNode.value
      self._adaptiveMutationFinal = adaptiveMutationNode.parameterValues.get('final', None)
    stochasticRankingNode = paramInput.findFirst('stochasticRanking')
    if stochasticRankingNode is not None:
      self._stochasticRanking = stochasticRankingNode.value
      self._stochasticRankingPf = stochasticRankingNode.parameterValues.get('pf', 0.45)
    ####################################################################################
    # ranking algorithm (mix-and-match survival criterion; default = Deb-2002)         #
    ####################################################################################
    rankingAlgorithmNode = paramInput.findFirst('rankingAlgorithm')
    if rankingAlgorithmNode is not None:
      self._rankingAlgorithmType = rankingAlgorithmNode.parameterValues.get('type', 'constrainedDomination')
    self._reconcileRankingVariant()
    self._rankingAlgorithmInstance = rankingHandlerReturnInstance(self, name=self._rankingAlgorithmType)
    # Did the user supply a <fitness> node? (base GeneticAlgorithm.handleInput read it already.)
    gaParamsNode = paramInput.findFirst('GAparams')
    hasFitnessNode = gaParamsNode is not None and gaParamsNode.findFirst('fitness') is not None
    if self._rankingAlgorithmType == 'feasibleFirstPenalty':
      # Penalty ranking ranks the scalar <fitness>; without it there is nothing to rank by.
      if not hasFitnessNode:
        self.raiseAnError(IOError, '<rankingAlgorithm type="feasibleFirstPenalty"> ranks a scalar '
                          'fitness, so a <fitness> node under <GAparams> is required (e.g. '
                          '<fitness type="feasibleFirst"/>). Either add one, or switch '
                          '<rankingAlgorithm> to "constrainedDomination".')
    else:
      # Under Deb-2002 constrained domination (and its epsilon/stochastic variants) the scalar
      # fitness plays NO role in selection or ranking; it is only computed and exported for
      # diagnostics. Make that unmistakable in the log when a <fitness> node is present.
      if hasFitnessNode:
        self.raiseAWarning('<fitness> is NOT used for selection or ranking under '
                           f'<rankingAlgorithm type="{self._rankingAlgorithmType}"> (Deb-2002 '
                           'constrained domination); it is computed and exported as the "fitness" '
                           'column for DIAGNOSTICS only. To rank by the penalized scalar fitness '
                           'instead, add <rankingAlgorithm type="feasibleFirstPenalty"/> as a child of '
                           '<MultiObjectiveGeneticAlgorithm>, next to <GAparams>. If you do not need the '
                           '"fitness" column, deleting <fitness> is safe and removes this warning.',
                           color='red')
        # <normalize> only rescales the diagnostic fitness scalar; since that scalar does not drive
        # selection under constrained domination, normalization here is a no-op for ranking too.
        if gaParamsNode.findFirst('fitness').findFirst('normalize') is not None:
          self.raiseAWarning('<normalize> under <fitness> only rescales the diagnostic fitness '
                             f'scalar, which under <rankingAlgorithm type="{self._rankingAlgorithmType}"> '
                             '(Deb-2002 constrained domination) plays NO role in selection or ranking; '
                             'the <normalize> setting therefore has no effect on the optimization '
                             'result and affects the exported "fitness" column only. It is load-bearing '
                             'for single-objective GA and for <rankingAlgorithm type="feasibleFirstPenalty">.',
                             color='red')

  def _reconcileRankingVariant(self):
    """
      Keep <rankingAlgorithm type> and its behavior nodes consistent. The epsilon-constrained and
      stochastic-ranking variants are switched on by <constraintEpsilon> and <stochasticRanking>;
      selecting the matching type without its node turns the behavior on with its documented default,
      and a node that contradicts the selected type is rejected instead of silently winning.
      @ In, None
      @ Out, None
    """
    rankType = self._rankingAlgorithmType
    if rankType == 'epsilonConstrained' and self._constraintEpsilon <= 0.0:
      self.raiseAnError(IOError, '<rankingAlgorithm type="epsilonConstrained"> needs a positive '
                        '<constraintEpsilon> (the constraint-violation tolerance); without it the '
                        'ranking is plain Deb-2002 constrained domination.')
    if rankType == 'stochasticRanking' and not self._stochasticRanking:
      self.raiseAMessage('<rankingAlgorithm type="stochasticRanking"> selected: enabling stochastic '
                         f'ranking with pf={self._stochasticRankingPf}.')
      self._stochasticRanking = True
    if rankType == 'constrainedDomination' and self._constraintEpsilon > 0.0:
      self.raiseAMessage(f'<constraintEpsilon>{self._constraintEpsilon}</constraintEpsilon> given: using '
                         'epsilon-constrained ranking (Takahama & Sato).')
      self._rankingAlgorithmType = 'epsilonConstrained'
    if rankType == 'constrainedDomination' and self._stochasticRanking:
      self._rankingAlgorithmType = 'stochasticRanking'
    if rankType == 'feasibleFirstPenalty' and (self._constraintEpsilon > 0.0 or self._stochasticRanking):
      self.raiseAnError(IOError, '<rankingAlgorithm type="feasibleFirstPenalty"> ranks the penalized '
                        'scalar fitness; <constraintEpsilon> and <stochasticRanking> apply only to '
                        'constrained-domination ranking and cannot be combined with it.')
    if self._constraintEpsilon > 0.0 and self._stochasticRanking:
      self.raiseAnError(IOError, '<constraintEpsilon> and <stochasticRanking> select different ranking '
                        'variants (epsilonConstrained and stochasticRanking); choose one.')

  def _addToSolutionExport(self, traj, rlz, acceptable):
    """
    Augments the solution export additions with the multi-objective rank and crowding distance metrics.
    @ In, traj, int, trajectory identifier for the current optimization run.
    @ In, rlz, dict, realization dictionary for the current generation.
    @ In, acceptable, set(str), candidate variable names allowed for solution export.
    @ Out, toAdd, dict, solution export additions for this realization.
    """
    toAdd = super()._addToSolutionExport(traj, rlz, acceptable)
    # 'age' is a per-generation, per-chromosome quantity written directly by the 'every'
    # writeSteps loop (rlzDict['age'] = self.popAges[i]). The single-objective base
    # (_addToSolutionExport) synthesizes a fallback age from self.popAges[0] whenever the
    # incoming realization lacks one; for the multi-objective final Pareto rows the
    # realization legitimately carries no 'age', and that base fallback would stamp an
    # arbitrary population age (popAges[0]) onto every final row. The final front is the
    # non-dominated archive, not aged population members, so record an unset age (nan ->
    # empty CSV cell) there rather than fabricate a value. The var must stay present so the
    # realization keeps the full expected column set (dropping it drops the row).
    if 'age' not in rlz:
      toAdd['age'] = np.atleast_1d(np.nan)
    if 'rank' in rlz:
      toAdd['rank'] = rlz['rank']
    elif self.multiBestRank is not None:
      toAdd['rank'] = np.atleast_1d(self.multiBestRank)
    if 'CD' in rlz:
      toAdd['CD'] = rlz['CD']
    elif self.multiBestCD is not None:
      toAdd['CD'] = np.atleast_1d(self.multiBestCD)
    return toAdd

  def _effectiveMutationProb(self):
    """
      Return the mutation probability to use this generation. With adaptive mutation enabled it is
      annealed linearly from the configured mutationProb (first generation) to the requested final
      value (last generation), defaulting the final value to 1/nVariables. Shared by every concrete
      multi-objective algorithm (NSGA-II, NSGA-III).
      @ In, None
      @ Out, prob, float, mutation probability for the current generation.
    """
    if not getattr(self, '_adaptiveMutation', False):
      return self._mutationProb
    if self.limit and self.limit > 1:
      progress = min(1.0, max(0.0, (self.counter - 1) / (self.limit - 1)))
    else:
      progress = 0.0
    nVariables = max(1, len(self.toBeSampled))
    finalProb = self._adaptiveMutationFinal if self._adaptiveMutationFinal is not None else 1.0 / nVariables
    return self._mutationProb + (finalProb - self._mutationProb) * progress

  def _rankingConstraintVals(self, constraintData):
    """
      Return the constraint values to use for this generation's non-dominated sort. Normally this is
      the supplied constraint data, but under stochastic ranking (Runarsson & Yao) the constraints are
      ignored (None) with probability pf so the generation is ranked by objectives only, stochastically
      balancing objective progress against feasibility. Drawing the coin here consumes one RNG sample
      per generation; with stochastic ranking disabled the data passes through unchanged (no draw).
      Shared by every concrete multi-objective algorithm (NSGA-II, NSGA-III).
      @ In, constraintData, np.array, constraint values for the population being ranked.
      @ Out, constraintVals, np.array or None, constraint values, or None to rank by objectives only.
    """
    if not getattr(self, '_stochasticRanking', False):
      return constraintData
    if float(randomUtils.random(dim=1, samples=1)) < self._stochasticRankingPf:
      return None
    return constraintData

  def _collectOptPointMulti(self, rlz, population, rank, CD, minObjVals, fitVals, constraintVals):
    """
    Collects the rank-1 (non-dominated) optimal points and their metrics from the current population.
    @ In, rlz, dict, realization dictionary for the current generation.
    @ In, population, xr.DataArray, population decision vectors (Gene dimension).
    @ In, rank, xr.DataArray, non-dominated sorting ranks per individual.
    @ In, CD, xr.DataArray, crowding distances per individual.
    @ In, minObjVals, array-like, minimization-space objective values per individual and objective.
    @ In, fitVals, dict, fitness values keyed by objective name.
    @ In, constraintVals, xr.DataArray, constraint values per individual.
    @ Out, optPointsDic, dict, rank-1 optimal points keyed by variable.
    """
    rankOneIDX = np.where(rank.data == 1)[0].tolist()
    optPoints = population[rankOneIDX]
    optMinObjVals = np.array(minObjVals)[:, rankOneIDX].T

    fitSet = None
    for count, key in enumerate(fitVals.keys()):
      data = fitVals[key][rankOneIDX]
      if count == 0:
        fitSet = data.to_dataset(name=key)
      else:
        fitSet[key] = data

    optConstraintVals = constraintVals.data[rankOneIDX]
    optRank = rank.data[rankOneIDX]
    optCD = CD.data[rankOneIDX]

    optPointsDic = {var: np.array(optPoints)[:, i] for i, var in enumerate(population.Gene.data)}
    optConstNew = [list(y) for y in zip(*optConstraintVals)]
    if len(optConstNew) > 0:
      optConstNew = xr.DataArray(optConstNew,
                                 dims=['Constraint', 'Evaluation'],
                                 coords={'Constraint': [y.name for y in (self._constraintFunctions + self._impConstraintFunctions)],
                                         'Evaluation': np.arange(np.shape(optConstNew)[1])})

    self.multiBestPoint = optPointsDic
    self.multiBestFitVals = fitSet
    self.multiBestMinObjVals = optMinObjVals
    self.multiBestConstraintVals = optConstNew
    self.multiBestRank = optRank
    self.multiBestCD = optCD
    self.multiBestOutputs = self._collectOutputsForPopulation(optPointsDic,
                                                              len(optRank),
                                                              dataset=rlz)
    if self._paretoArchiveEnabled:
      self._mergeIntoParetoArchive(optPointsDic, optMinObjVals, fitSet, optConstNew, self.multiBestOutputs)
      self._applyParetoArchiveToMultiBest()
    return optPointsDic

  def _mergeIntoParetoArchive(self, pointsDic, minObjVals, fitSet, constraintVals, outputs):
    """
    Merge the current generation's rank-1 front into the persistent Pareto archive,
    keeping only the mutually non-dominated solutions (minimization space). All parallel
    per-solution data (decision variables, objectives, fitness, constraints, outputs) is
    carried so the archived front can be reported with the same columns as a normal front.
    @ In, pointsDic, dict, rank-1 decision values keyed by variable name.
    @ In, minObjVals, np.ndarray, (nPoints, nObjectives) minimization-space objective values.
    @ In, fitSet, xr.Dataset, fitness values keyed by objective name for the rank-1 points.
    @ In, constraintVals, xr.DataArray or list, (Constraint, Evaluation) constraint values, or [] if none.
    @ In, outputs, dict, cached non-decision/non-objective outputs keyed by variable name.
    @ Out, None.
    """
    varNames = list(pointsDic.keys())
    curDecision = np.column_stack([np.asarray(pointsDic[v], dtype=float) for v in varNames]) if varNames else np.empty((minObjVals.shape[0], 0))
    curObj = np.asarray(minObjVals, dtype=float)
    fitKeys = list(fitSet.keys())
    curFit = np.column_stack([np.asarray(fitSet[k].data, dtype=float) for k in fitKeys]) if fitKeys else np.empty((curObj.shape[0], 0))
    hasConstr = hasattr(constraintVals, 'values') and getattr(constraintVals, 'size', 0) != 0
    constrNames = [str(c) for c in constraintVals.Constraint.values] if hasConstr else []
    curConstr = np.asarray(constraintVals.values, dtype=float).T if hasConstr else np.empty((curObj.shape[0], 0))
    outNames = list(outputs.keys()) if isinstance(outputs, dict) else []
    curOut = {name: list(np.atleast_1d(outputs[name])) for name in outNames}

    if self._paretoArchive is None:
      prevObj = np.empty((0, curObj.shape[1]))
      prevDecision = np.empty((0, curDecision.shape[1]))
      prevFit = np.empty((0, curFit.shape[1]))
      prevConstr = np.empty((0, curConstr.shape[1]))
      prevOut = {name: [] for name in outNames}
    else:
      prevObj = self._paretoArchive['obj']
      prevDecision = self._paretoArchive['decision']
      prevFit = self._paretoArchive['fit']
      prevConstr = self._paretoArchive['constr']
      prevOut = self._paretoArchive['outputs']

    minMask = np.ones(curObj.shape[1], dtype=bool)  # archive objectives are already in minimization space
    _, kept = frontUtils.updateParetoArchive(prevObj, curObj, minMask=minMask,
                                             maxArchiveSize=self._paretoArchiveMaxSize)
    stackedDecision = np.vstack([prevDecision, curDecision])
    stackedObj = np.vstack([prevObj, curObj])
    stackedFit = np.vstack([prevFit, curFit])
    stackedConstr = np.vstack([prevConstr, curConstr])
    stackedOut = {name: list(prevOut.get(name, [])) + curOut.get(name, []) for name in outNames}

    self._paretoArchive = {
        'varNames': varNames,
        'decision': stackedDecision[kept],
        'obj': stackedObj[kept],
        'fitKeys': fitKeys,
        'fit': stackedFit[kept],
        'constrNames': constrNames,
        'constr': stackedConstr[kept],
        'outNames': outNames,
        'outputs': {name: [stackedOut[name][i] for i in kept] for name in outNames},
    }

  def _applyParetoArchiveToMultiBest(self):
    """
    Overwrite the multiBest* solution-export containers with the accumulated Pareto archive
    so the reported front is the best non-dominated set found over the whole run. Ranks are
    all 1 (the archive is mutually non-dominated) and crowding distances are recomputed on the
    archived objectives.
    @ Out, None.
    """
    archive = self._paretoArchive
    nPoints = archive['obj'].shape[0]
    self.multiBestPoint = {var: archive['decision'][:, i] for i, var in enumerate(archive['varNames'])}
    self.multiBestMinObjVals = archive['obj']
    fitSet = None
    for count, key in enumerate(archive['fitKeys']):
      dataArray = xr.DataArray(archive['fit'][:, count], dims=['chromosome'], coords={'chromosome': np.arange(nPoints)})
      if count == 0:
        fitSet = dataArray.to_dataset(name=key)
      else:
        fitSet[key] = dataArray
    self.multiBestFitVals = fitSet
    if archive['constrNames']:
      self.multiBestConstraintVals = xr.DataArray(archive['constr'].T,
                                                  dims=['Constraint', 'Evaluation'],
                                                  coords={'Constraint': archive['constrNames'],
                                                          'Evaluation': np.arange(nPoints)})
    else:
      self.multiBestConstraintVals = []
    self.multiBestRank = np.ones(nPoints, dtype=int)
    self.multiBestCD = frontUtils.crowdingDistance(np.ones(nPoints, dtype=int), nPoints, archive['obj'])
    self.multiBestOutputs = {name: archive['outputs'][name] for name in archive['outNames']}

  def _resolveNewGeneration(self, traj, rlz, info, pastPop, minObjVals, fitVals, constraintVals, ranks=None, CD=None):
    """
      Handle generation resolution for multi-objective GA variants.

      Flowchart::

            +---------------+
            | non-dom rank  |
            +-------+-------+
                    |
                    v
            +---------------+
            | record fronts |
            +-------+-------+
                    |
                    v
            +---------------+
            | export fronts |
            +-------+-------+
                    |
                    v
            +---------------+
            | update Pareto |
            +---------------+

      @ In, traj, int, trajectory identifier for the current optimization run
      @ In, rlz, xr.Dataset, evaluated offspring realization for this generation
      @ In, info, dict, identifying information about the realization (step, traj, etc.)
      @ In, pastPop, xr.DataArray, population from the previous generation
      @ In, minObjVals, list, minimization-space objective values per objective and individual
      @ In, fitVals, dict, population fitness values keyed by objective name
      @ In, constraintVals, xr.DataArray, calculated constraint values per individual
      @ In, ranks, xr.DataArray, optional, non-dominated sorting ranks per individual
      @ In, CD, xr.DataArray, optional, crowding distances per individual
      @ Out, None
    """
    self.raiseADebug(f'Trajectory {traj} iteration {info["step"]} resolving multi-objective generation ...')
    self._stepTracker[traj]['opt'] = (rlz, info)
    acceptable = 'accepted' if self.counter > 1 else 'first'
    converged = self._updateConvergence(traj, rlz, pastPop, acceptable)
    if converged:
      self._closeTrajectory(traj, 'converge', 'converged', self.multiBestMinObjVals)

    if self._writeSteps == 'every':
      popSize = rlz.sizes.get('RAVEN_sample_ID', 0)
      solutionExportVars = set()
      solutionExportOutputs = []
      if hasattr(self, '_solutionExport') and self._solutionExport is not None:
        inputs = self._solutionExport.getVars('input') or []
        solutionExportOutputs = self._solutionExport.getVars('output') or []
        outputs = solutionExportOutputs
        solutionExportVars.update(inputs)
        solutionExportVars.update(outputs)
      solutionExportVars.update(self.dependentSample.keys())
      for i in range(popSize):
        survivorSlice = self.population.isel(chromosome=i)
        rlzDict = survivorSlice.to_series().to_dict()
        for j in range(len(self._objectiveVar)):
          rlzDict[self._objectiveVar[j]] = self.popMinObjVals[j][i]
        rlzDict['batchId'] = self.batchId
        rlzDict['rank'] = np.atleast_1d(ranks.data)[i] if ranks is not None else np.atleast_1d(self.popRanks.data)[i]
        rlzDict['CD'] = np.atleast_1d(CD.data)[i] if CD is not None else np.atleast_1d(self.popCrowdingDist.data)[i]
        if self.popAges is not None:
          rlzDict['age'] = self.popAges[i]
        fitValsContainer = fitVals if isinstance(fitVals, dict) else self.popFitVals
        for fitName in fitValsContainer.keys():
          rlzDict[f'FitnessEvaluation_{fitName}'] = fitValsContainer[fitName].data[i]
        for ind, consName in enumerate([y.name for y in (self._constraintFunctions + self._impConstraintFunctions)]):
          rlzDict[f'ConstraintEvaluation_{consName}'] = constraintVals.data[i, ind]
        cachedOutputs = self._retrieveCachedOutputs(self._chromosomeDictFromPopulation(self.population, i), dataset=rlz)
        for var in solutionExportVars:
          if var in rlzDict:
            continue
          if isinstance(var, str) and var.startswith('FitnessEvaluation_'):
            baseVar = var[len('FitnessEvaluation_'):]
            value = None
            if isinstance(fitValsContainer, dict) and baseVar in fitValsContainer:
              value = fitValsContainer[baseVar].data[i]
            elif hasattr(self.popFitVals, 'keys') and baseVar in self.popFitVals:
              value = self.popFitVals[baseVar].data[i]
            elif baseVar in cachedOutputs:
              value = cachedOutputs[baseVar]
            elif baseVar in rlz.data_vars:
              baseArray = np.asarray(rlz[baseVar].data)
              if baseArray.ndim == 0:
                value = baseArray.item()
              elif baseArray.shape[0] > i:
                value = np.take(baseArray, i, axis=0)
            if value is not None:
              rlzDict[var] = value
            continue
          if var in cachedOutputs:
            rlzDict[var] = cachedOutputs[var]
        self._updateSolutionExport(traj, rlzDict, acceptable, None)

    if acceptable in ('accepted', 'first'):
      exportInputs = self._solutionExport.getVars('input') if self._solutionExport is not None else []
      exportOutputs = self._solutionExport.getVars('output') if self._solutionExport is not None else []
      requestedInputs = set(exportInputs or []) | set(self.toBeSampled.keys())
      requestedOutputs = set(exportOutputs or [])
      bestRlz = {}
      if isinstance(self.multiBestPoint, dict):
        for var in requestedInputs:
          if var in self.multiBestPoint:
            bestRlz[var] = np.atleast_1d(self.multiBestPoint[var])
      if isinstance(self.multiBestOutputs, dict):
        for var, values in self.multiBestOutputs.items():
          if var in requestedOutputs and var not in bestRlz:
            bestRlz[var] = np.asarray(values)
      for i in range(len(self._objectiveVar)):
        bestRlz[self._objectiveVar[i]] = [item[i] for item in self.multiBestMinObjVals]
      bestRlz['rank'] = self.multiBestRank
      bestRlz['CD'] = self.multiBestCD
      if self.multiBestConstraintVals is not None and len(self.multiBestConstraintVals) != 0:
        for ind, consName in enumerate(self.multiBestConstraintVals.Constraint):
          name = consName.item() if hasattr(consName, 'item') else str(consName)
          bestRlz[f'ConstraintEvaluation_{name}'] = self.multiBestConstraintVals[ind].values
      for fitName in self.multiBestFitVals.keys():
        bestRlz[f'FitnessEvaluation_{fitName}'] = self.multiBestFitVals[fitName].data
      if isinstance(self.multiBestOutputs, dict):
        for name in requestedOutputs:
          if isinstance(name, str) and name.startswith('FitnessEvaluation_') and name not in bestRlz:
            baseVar = name[len('FitnessEvaluation_'):]
            if baseVar in self.multiBestFitVals:
              bestRlz[name] = self.multiBestFitVals[baseVar].data
            elif baseVar in self.multiBestOutputs:
              bestRlz[name] = np.asarray(self.multiBestOutputs[baseVar])
      elif hasattr(self.multiBestFitVals, 'keys'):
        for name in requestedOutputs:
          if isinstance(name, str) and name.startswith('FitnessEvaluation_') and name not in bestRlz:
            baseVar = name[len('FitnessEvaluation_'):]
            if baseVar in self.multiBestFitVals:
              bestRlz[name] = self.multiBestFitVals[baseVar].data
      bestRlz.update(self.multiBestPoint)
      self._optPointHistory[traj].append((bestRlz, info))

  def _validateFinalFront(self, candidate):
    """
    Warns if the final-export candidate is dominated by existing population members via non-dominated ranking.
    @ In, candidate, dict, realization for the candidate final-front point.
    @ Out, None.
    """
    if getattr(self, 'popFitVals', None) is None or getattr(self, 'popMinObjVals', None) is None:
      return

    def asArray(values):
      """
      Cast a DataArray or list of objective values to a 1-D float numpy array.
      @ In, values, array-like, values from a DataArray or list to cast to ndarray.
      @ Out, array, np.ndarray, values converted to a float array.
      """
      return np.asarray(values.data if hasattr(values, 'data') else values, dtype=float)

    popMinObjVals = np.column_stack([np.atleast_1d(asArray(vals)) for vals in self.popMinObjVals])
    # Finalization candidates are stored in minimization space; convert to original
    # signs below only for Pareto ranking with explicit objective directions.
    try:
      candidateMinObjVals = np.array([float(np.atleast_1d(candidate[obj])[0]) for obj in self._objectiveVar], dtype=float)
    except KeyError:
      self.raiseADebug('Final-front validation skipped: candidate lacks objective entries.')
      return

    combined = np.vstack([popMinObjVals, candidateMinObjVals])
    # Rank final-front candidates with user-facing objective signs and
    # explicit objective directions, matching the NSGA-II survivor ranking.
    combinedExternalObjVals = np.array(
        [[self._objMult[obj] * val for obj, val in zip(self._objectiveVar, solution)]
         for solution in combined], dtype=float)
    minMask = np.array([optType == "min" for optType in self._minMax], dtype=bool)
    ranks = np.array(frontUtils.rankNonDominatedFrontiers(combinedExternalObjVals, minMask=minMask))
    candidateRank = ranks[-1]
    bestRank = ranks[:-1].min() if combined.shape[0] > 1 else candidateRank
    if candidateRank > bestRank:
      self.raiseAWarning('Final export candidate is dominated by existing population members '
                         f'(rank {candidateRank} vs best rank {bestRank}).')

  def _useRealization(self, info, rlz):
    """
      Process the evaluated offspring of one multi-objective generation: compute constraints and
      fitness, then hand the generation to the algorithm-specific _processGeneration.
      @ In, info, dict, identifying information about the realization (step, traj, etc.)
      @ In, rlz, xr.Dataset, evaluated offspring realizations for this generation
      @ Out, None
    """
    info['step'] = self.counter
    traj = info['traj']
    for t in self._activeTraj[1:]:
      self._closeTrajectory(t, 'cancel', 'Currently GA is single trajectory', 0)
    self.incrementIteration(traj)

    self._prunePopulationCache()
    self._cacheEvaluations(rlz)

    offspring = datasetToDataArray(rlz, list(self.toBeSampled))
    # minObjVals are objective values in RAVEN minimization space; maximization objectives
    # have already been multiplied by -1 by RavenSampled before GA/NSGA-II ranking.
    offspringMinObjVals = [list(np.atleast_1d(rlz[obj].data)) for obj in self._objectiveVar]

    offspringConstraintVals = constraintHandling(self, rlz, offspring, offspringMinObjVals)

    normRlz, offspringConstraintVals = self._normalizeRealization(rlz, offspringConstraintVals)

    offspringFitVals = self._fitnessInstance(normRlz,
                                              objVar=self._objectiveVar,
                                              a=self._objCoeff,
                                              b=self._penaltyCoeff,
                                              penalty=None,
                                              scale=self._scale,
                                              shift=self._shift,
                                              constraintFunction=offspringConstraintVals,
                                              constraintNum=self._numOfConst,
                                              type=self._minMax)

    # NOTE: _sampledPopulationInfo is deliberately NOT filled here. The RavenSampled population search
    # compares fitness with an elementwise any(), which admits Pareto-dominated points into the final
    # export; the multi-objective final front comes from the survivor population / Pareto archive.

    self._processGeneration(info,
                            rlz,
                            offspring,
                            offspringMinObjVals,
                            offspringFitVals,
                            offspringConstraintVals)

  def _processGeneration(self, info, rlz, offspring, offspringMinObjVals,
                          offspringFitVals, offspringConstraintVals):
    """
      Perform the strategy-specific portion of the multi-objective update.
      Subclasses (e.g. NSGA-II) must implement this method.
      @ In, info, dict, identifying information about the realization (step, traj, etc.)
      @ In, rlz, xr.Dataset, evaluated offspring realization for this generation
      @ In, offspring, xr.DataArray, offspring decision vectors (Gene dimension)
      @ In, offspringMinObjVals, list, minimization-space objective values per objective and offspring
      @ In, offspringFitVals, dict, offspring fitness values keyed by objective name
      @ In, offspringConstraintVals, xr.DataArray, calculated constraint values per offspring
      @ Out, None
    """
    raise NotImplementedError(f'{self.__class__.__name__} must implement "_processGeneration".')

  def _recombine(self):
    """
      Select parents and cross them over. The default is RAVEN's scheme: _nParents parents, every
      pairing of them crossed (2 * comb(_nParents, 2) children), the first populationSize kept. NSGA-III
      overrides it with the independent pairs of Deb & Jain (2014).
      @ In, None
      @ Out, children, xr.DataArray, children before mutation (chromosome x Gene)
    """
    parents = self._parentSelectionInstance(self.population,
                                            variables=list(self.toBeSampled),
                                            fitness=self.popFitVals,
                                            kSelection=self._kSelection,
                                            nParents=self._nParents,
                                            rank=self.popRanks,
                                            crowdDistance=self.popCrowdingDist,
                                            objVar=self._objectiveVar,
                                            isMultiObjective=True)
    return self._crossoverInstance(parents=parents,
                                   variables=list(self.toBeSampled),
                                   crossoverProb=self._crossoverProb,
                                   points=self._crossoverPoints,
                                   distDict=self.distDict,
                                   files=self.assemblerDict['Files'], # plugin operators (e.g. PRLO) read their data files from here
                                   **self._crossoverOptions)

  def _spawnNextGeneration(self, traj, info, rlz):
    """
      The part of a generation every multi-objective algorithm shares once its survivors are in
      self.population / popRanks / popCrowdingDist / popMinObjVals / popFitVals / popConstraintVals:
      export the generation, check convergence, select parents, cross over, mutate, repair
      permutation genes when needed, and submit the children. NSGA-II and NSGA-III differ only in how
      they choose the survivors and in the parent-selection operator they set up in handleInput.
      @ In, traj, int, the trajectory being advanced
      @ In, info, dict, identifier of the realization being processed
      @ In, rlz, xr.Dataset, evaluated realizations for the current generation
      @ Out, None
    """
    self.popAgesArray = np.array(self.popAges)

    if not hasattr(self, 'prevPopInputs') or self.prevPopInputs is None:
      self.prevPopInputs = None

    self._collectOptPointMulti(rlz,
                               self.population,
                               self.popRanks,
                               self.popCrowdingDist,
                               self.popMinObjVals,
                               self.popFitVals,
                               self.popConstraintVals)

    self._resolveNewGeneration(traj,
                               rlz,
                               info,
                               self.prevPopInputs,
                               self.popMinObjVals,
                               self.popFitVals,
                               self.popConstraintVals,
                               self.popRanks,
                               self.popCrowdingDist)

    childrenXover = self._recombine()

    childrenMutated = self._mutationInstance(childrenXover, self.distDict, # positional: plugin mutators may name these offSprings/distDict
                                             locs=self._mutationLocs,
                                             mutationProb=self._effectiveMutationProb(),
                                             variables=list(self.toBeSampled),
                                             files=self.assemblerDict['Files'],
                                             **self._mutationOptions)

    needsRepair = False
    for chrom in range(min(self._nChildren, len(childrenMutated))):
      unique = set(childrenMutated.data[chrom, :])
      if len(childrenMutated.data[chrom, :]) != len(unique):
        for var in self.toBeSampled:
          if (hasattr(self.distDict[var], 'strategy') and
              self.distDict[var].strategy == 'withoutReplacement'):
            needsRepair = True
            break
      if needsRepair:
        break

    if needsRepair:
      children = self._repairInstance(childrenMutated,
                                      variables=list(self.toBeSampled),
                                      distInfo=self.distDict)
    else:
      children = childrenMutated

    children = children[:self._populationSize, :]

    daChildren = xr.DataArray(children,
                              dims=['chromosome', 'Gene'],
                              coords={'chromosome': np.arange(np.shape(children)[0]),
                                      'Gene': list(self.toBeSampled)})

    for i in range(self.batch):
      newRlz = {}
      for _, var in enumerate(self.toBeSampled.keys()):
        newRlz[var] = float(daChildren.loc[i, var].values)
      self._submitRun(newRlz, traj, self.getIteration(traj))

    self.prevPopInputs = deepcopy(self.population)

  def _checkConvHypervolume(self, traj, **kwargs):
    r"""
    Convergence check on the relative change of the Pareto-front hypervolume indicator between
    successive generations. The hypervolume of a rank-1 front $\mathcal{F}$ (in RAVEN minimization
    space) with respect to a reference point $\mathbf{r}$ is the Lebesgue measure of the region
    dominated by the front and bounded by $\mathbf{r}$,
    \begin{equation*}
      \mathrm{HV}(\mathcal{F},\mathbf{r}) =
        \Lambda\!\left(\bigcup_{\mathbf{f}\in\mathcal{F}}
        [f_1,r_1]\times\cdots\times[f_M,r_M]\right),
    \end{equation*}
    computed by frontUtils.hypervolume. The current and previous fronts share a common reference
    (the union nadir offset by a positive margin; see _hypervolumeReference) so the volumes are
    comparable. Convergence is declared when the relative change
    \begin{equation*}
      \delta = \frac{\left|\mathrm{HV}^{(t)}-\mathrm{HV}^{(t-1)}\right|}{\left|\mathrm{HV}^{(t-1)}\right|}
    \end{equation*}
    falls below the user-provided \xmlNode{hypervolume} criterion.
    @ In, traj, int, trajectory identifier for the current optimization run.
    @ In, **kwargs, dict, additional convergence inputs (unused).
    @ Out, converged, bool, True if the relative hypervolume change is below the criterion.
    """
    if not hasattr(self, 'popRanks') or not hasattr(self, 'popMinObjVals'):
      return False
    rank1Indices = np.where(self.popRanks.data == 1)[0]
    if len(rank1Indices) == 0:
      return False
    currentFront = [[self.popMinObjVals[j][idx] for j in range(len(self._objectiveVar))]
                    for idx in rank1Indices]
    if not hasattr(self, '_paretoFrontHistory'):
      self._paretoFrontHistory = {}
    previousFront = self._paretoFrontHistory.get(traj)
    self._paretoFrontHistory[traj] = currentFront
    if previousFront is None:
      # No earlier front to compare against yet; record this one and continue.
      return False
    reference = self._hypervolumeReference(currentFront, previousFront)
    currentHV = frontUtils.hypervolume(currentFront, reference)
    previousHV = frontUtils.hypervolume(previousFront, reference)
    if not hasattr(self, '_hvHistory'):
      self._hvHistory = {}
    self._hvHistory.setdefault(traj, []).append(currentHV)
    if mathUtils.compareFloats(previousHV, 0.0, 1e-14):
      relChange = 0.0 if mathUtils.compareFloats(currentHV, 0.0, 1e-14) else float('inf')
    else:
      relChange = abs(currentHV - previousHV) / abs(previousHV)
    threshold = self._convergenceCriteria.get('hypervolume', 0.01)
    converged = relChange < threshold
    self.raiseADebug(self.convFormat.format(
        name='Hypervolume',
        conv=str(converged),
        got=relChange,
        req=threshold))
    return converged

  def _hypervolumeReference(self, currentFront, previousFront, marginFraction=0.1):
    """
    Build a reference point that is strictly worse (larger, in minimization space) than every
    point of both fronts. The reference is the per-objective nadir of the union of the two fronts
    plus a positive margin proportional to each objective's range. Using an additive margin rather
    than a multiplicative factor (the previous implementation used nadir * 1.1) keeps the reference
    valid when objectives are zero or negative, which is common after RAVEN converts maximization
    objectives to minimization space.
    @ In, currentFront, list(list(float)), current rank-1 front in minimization space.
    @ In, previousFront, list(list(float)), previous rank-1 front in minimization space.
    @ In, marginFraction, float, fractional margin added beyond the union nadir.
    @ Out, reference, list(float), reference point for the hypervolume computation.
    """
    union = np.array(currentFront + previousFront, dtype=float)
    nadir = union.max(axis=0)
    ideal = union.min(axis=0)
    ranges = nadir - ideal
    margins = np.where(ranges > 0, marginFraction * ranges, marginFraction * np.maximum(np.abs(nadir), 1.0))
    reference = nadir + np.maximum(margins, 1e-12)
    return reference.tolist()

  def _checkConvSpread(self, traj, **kwargs):
    r"""
    Convergence check on Deb's spread metric $\Delta$ of the rank-1 front (see _computeSpread, two
    objectives only, with the end-point terms taken as zero).
    Convergence is declared when $\Delta < \tau_{\text{spread}}$, the user-provided
    \xmlNode{spread} criterion (requires at least 3 distinct rank-1 points).
    @ In, traj, int, trajectory identifier for the current optimization run.
    @ In, **kwargs, dict, additional convergence inputs (unused).
    @ Out, converged, bool, True if the spread $\Delta$ is below the spread criterion.
    """
    if not hasattr(self, 'popRanks') or not hasattr(self, 'popMinObjVals'):
      return False
    rank1Indices = np.where(self.popRanks.data == 1)[0]
    if len(rank1Indices) < 3:
      return False
    # duplicates of one point make every gap zero, which reads as a perfectly uniform front; measure
    # the distinct points only, and require at least three of them
    front = np.unique([[self.popMinObjVals[j][idx] for j in range(len(self._objectiveVar))]
                       for idx in rank1Indices], axis=0)
    if len(front) < 3:
      return False
    spread = self._computeSpread(front)
    threshold = self._convergenceCriteria.get('spread', 0.5)
    converged = spread < threshold
    self.raiseADebug(self.convFormat.format(
        name='Spread',
        conv=str(converged),
        got=spread,
        req=threshold))
    return converged

  def _computeSpread(self, front):
    """
      Deb's spread metric $\Delta$ of a front; see frontUtils.computeSpread.
      @ In, front, list(list(float)), Pareto front points in objective space.
      @ Out, spread, float, Deb's spread metric for the front.
    """
    return frontUtils.computeSpread(front)

  def _checkConvSpacing(self, traj, **kwargs):
    r"""
    Convergence check on Schott's spacing metric $S$ (deviation of L1 nearest-neighbour distances)
    of the rank-1 front (see _computeSpacing). Convergence is declared when
    $S < \tau_{\text{spacing}}$, the user-provided \xmlNode{spacing} criterion
    (requires at least 3 distinct rank-1 points).
    @ In, traj, int, trajectory identifier for the current optimization run.
    @ In, **kwargs, dict, additional convergence inputs (unused).
    @ Out, converged, bool, True if the spacing $S$ is below the spacing criterion.
    """
    if not hasattr(self, 'popRanks') or not hasattr(self, 'popMinObjVals'):
      return False
    rank1Indices = np.where(self.popRanks.data == 1)[0]
    if len(rank1Indices) < 3:
      return False
    # as for spread, duplicates would hide uneven spacing behind zero nearest-neighbour distances
    front = np.unique([[self.popMinObjVals[j][idx] for j in range(len(self._objectiveVar))]
                       for idx in rank1Indices], axis=0)
    if len(front) < 3:
      return False
    spacing = self._computeSpacing(front)
    threshold = self._convergenceCriteria.get('spacing', 0.5)
    converged = spacing < threshold
    self.raiseADebug(self.convFormat.format(
        name='Spacing',
        conv=str(converged),
        got=spacing,
        req=threshold))
    return converged

  def _computeSpacing(self, front):
    """
      Schott's spacing metric of a front; see frontUtils.computeSpacing.
      @ In, front, list(list(float)), Pareto front points in objective space.
      @ Out, spacing, float, the spacing metric for the front.
    """
    return frontUtils.computeSpacing(front)

  def _checkConvMaxSpread(self, traj, **kwargs):
    r"""
    Convergence check on the rank-1 front's max-spread metric $S$ (see _computeMaxSpread, which
    defines $S=\sqrt{\sum_{m=1}^{M} R_m^2}$ from the per-objective ranges $R_m$). Let $S^{(t)}$ be
    the max-spread of the current generation's rank-1 front and $S^{(t-1)}$ that of the previous
    generation; convergence is declared when the relative change
    \begin{equation*}
      \delta = \frac{\left|\,S^{(t)} - S^{(t-1)}\,\right|}{S^{(t-1)}}
    \end{equation*}
    falls below the user-provided \xmlNode{maxSpread} criterion. By convention $\delta=\infty$
    when $S^{(t-1)}=0$ (no convergence until the previous front has nonzero extent).
    @ In, traj, int, trajectory identifier for the current optimization run.
    @ In, **kwargs, dict, additional convergence inputs (unused).
    @ Out, converged, bool, True if the relative max-spread change is below the maxSpread criterion.
    """
    if len(self._optPointHistory[traj]) < 2:
      return False
    if not hasattr(self, 'popRanks') or not hasattr(self, 'popMinObjVals'):
      return False
    rank1Indices = np.where(self.popRanks.data == 1)[0]
    if len(rank1Indices) == 0:
      return False
    currentFront = []
    for idx in rank1Indices:
      point = [self.popMinObjVals[j][idx] for j in range(len(self._objectiveVar))]
      currentFront.append(point)

    prevOpt, _ = self._optPointHistory[traj][-2]
    if 'rank' not in prevOpt:
      return False
    prevRank1 = np.where(np.array(prevOpt['rank']) == 1)[0]
    if len(prevRank1) == 0:
      return False
    prevFront = []
    for idx in prevRank1:
      point = [prevOpt[self._objectiveVar[j]][idx] for j in range(len(self._objectiveVar))]
      prevFront.append(point)

    currentMaxSpread = self._computeMaxSpread(currentFront)
    prevMaxSpread = self._computeMaxSpread(prevFront)

    if mathUtils.compareFloats(prevMaxSpread, 0.0, 1e-14):
      relChange = float('inf')
    else:
      relChange = abs(currentMaxSpread - prevMaxSpread) / prevMaxSpread

    threshold = self._convergenceCriteria.get('maxSpread', 0.05)
    converged = relChange < threshold

    self.raiseADebug(self.convFormat.format(
        name='MaxSpread',
        conv=str(converged),
        got=relChange,
        req=threshold))

    return converged

  def _computeMaxSpread(self, front):
    """
      Maximum spread of a front; see frontUtils.computeMaxSpread.
      @ In, front, list(list(float)), Pareto front points in objective space.
      @ Out, maxSpread, float, Euclidean norm of the per-objective ranges.
    """
    return frontUtils.computeMaxSpread(front)

  def _checkConvRank1Ratio(self, traj, **kwargs):
    r"""
    Convergence check on the fraction of the population that belongs to the first non-dominated
    front. With $N_1^{(t)}$ rank-1 individuals in a population of size $N$, the ratio is
    \begin{equation*}
      \rho^{(t)} = \frac{N_1^{(t)}}{N}\,.
    \end{equation*}
    Convergence is declared only once the front has both saturated and stabilized: over the last
    $G=3$ generations every $\rho \ge \tau_{\text{rank1Ratio}}$ (the user \xmlNode{rank1Ratio}
    criterion) and the spread of those ratios, $\max\rho-\min\rho$, stays below $0.1$.
    @ In, traj, int, trajectory identifier for the current optimization run.
    @ In, **kwargs, dict, additional convergence inputs (unused).
    @ Out, converged, bool, True if the rank-1 ratio is high and stable.
    """
    if not hasattr(self, 'popRanks'):
      return False
    if not hasattr(self, '_populationSize') or self._populationSize == 0:
      return False
    rank1Count = np.sum(self.popRanks.data == 1)
    ratio = rank1Count / self._populationSize
    if not hasattr(self, '_rank1History'):
      self._rank1History = {}
    if traj not in self._rank1History:
      self._rank1History[traj] = []
    self._rank1History[traj].append(ratio)
    threshold = self._convergenceCriteria.get('rank1Ratio', 0.5)
    stableGenerations = 3
    if len(self._rank1History[traj]) < stableGenerations:
      converged = False
    else:
      recentRatios = self._rank1History[traj][-stableGenerations:]
      allAboveThreshold = all(r >= threshold for r in recentRatios)
      variation = max(recentRatios) - min(recentRatios)
      converged = allAboveThreshold and variation < 0.1
    self.raiseADebug(self.convFormat.format(
        name='Rank1Ratio',
        conv=str(converged),
        got=ratio,
        req=threshold))
    return converged
