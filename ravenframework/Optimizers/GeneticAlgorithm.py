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
  Genetic Algorithm class for global optimization.
  This class contains the API and interface for performing
  Genetic Algorithm-based optimization. Multiple strategies for
  mutations, cross-overs, etc. are available.
  Created June,3,2020
  @authors: Mohammad Abdo, Diego Mandelli, Andrea Alfonsi, Junyung Kim,
    Joshua Cogliati
  References
    ----------
       [1] Holland, John H. "Genetic algorithms." Scientific American 267.1 (1992): 66-73.
       [2] Z. Michalewicz, "Genetic Algorithms. + Data Structures. = Evolution Programs," Third, Revised and Extended Edition, Springer (1996).
       [3] Deb, Kalyanmoy, et al. "A fast and elitist multiobjective genetic algorithm: NSGA-II." IEEE transactions on evolutionary computation 6.2 (2002): 182-197.
       [4] Deb, Kalyanmoy. "An efficient constraint handling method for genetic algorithms." Computer methods in applied mechanics and engineering 186.2-4 (2000): 311-338.
                                                                +--------------------------+
                                                                |     AdaptiveSampler      |
                                                                |--------------------------|
                                                                |                          |
                                                                +--------------------------+
                                                                               .
                                                                              /_\
                                                                               |
                                                                               |
                                                                               |
                                                                               |
                                                                               |
                                                                +--------------------------------+
                                                                |           Optimizer            |
                                                                |--------------------------------|
                                                                | _activeTraj                    |
                                                                | _cancelledTraj                 |
                                                                | _constraintFunctions           |
                                                                | _convergedTraj                 |
                                                                | _impConstraintFunctions        |
                                                                | _initSampler                   |
                                                                | _initialValues                 |
                                                                | _initialValuesFromInput        |
                                                                | _minMax                        |
                                                                | _numRepeatSamples              |
                                                                | _objectiveVar                  |
                                                                | _requireSolnExport             |
                                                                | _seed                          |
                                                                | _trajCounter                   |
                                                                | _variableBounds                |
                                                                | assemblerDict                  |
                                                                | metadataKeys                   |
                                                                | optAssemblerList               |
                                                                |--------------------------------|
                                                                | __init__                       |
                                                                | _addTrackingInfo               |
                                                                | _closeTrajectory               |
                                                                | _collectOptPoint               |
                                                                | _initializeInitSampler         |
                                                                | _localGenerateAssembler        |
                                                                | _localWhatDoINeed              |
                                                                | _updateSolutionExport          |
                                                                | amIreadyToProvideAnInput       |
                                                                | checkConvergence               |
                                                                | denormalizeData                |
                                                                | denormalizeVariable            |
                                                                | flush                          |
                                                                | getInputSpecification          |
                                                                | handleInput                    |
                                                                | initialize                     |
                                                                | initializeTrajectory           |
                                                                | localInputAndChecks            |
                                                                | needDenormalized               |
                                                                | normalizeData                  |
                                                                | userManualDescription          |
                                                                +--------------------------------+
                                                                                 .
                                                                                /_\
                                                                                 |
                                                                                 |
                                                                                 |
                                                                                 |
                                                                                 |
                                                                +------------------------------------+
                                                                |            RavenSampled            |
                                                                |------------------------------------|
                                                                | __stepCounter                      |
                                                                | _maxHistLen                        |
                                                                | _optPointHistory                   |
                                                                | _rerunsSinceAccept                 |
                                                                | _stepTracker                       |
                                                                | _submissionQueue                   |
                                                                | _writeSteps                        |
                                                                | batch                              |
                                                                | batchId                            |
                                                                | convFormat                         |
                                                                | inputInfo                          |
                                                                | limit                              |
                                                                | type                               |
                                                                | values                             |
                                                                |------------------------------------|
                                                                | __init__                           |
                                                                | _addToSolutionExport               |
                                                                | _applyBoundaryConstraints          |
                                                                | _applyFunctionalConstraints        |
                                                                | _cancelAssociatedJobs              |
                                                                | _checkAcceptability                |
                                                                | _checkBoundaryConstraints          |
                                                                | _checkForImprovement               |
                                                                | _checkFunctionalConstraints        |
                                                                | _checkImpFunctionalConstraints     |
                                                                | _closeTrajectory                   |
                                                                | _handleExplicitConstraints         |
                                                                | _handleImplicitConstraints         |
                                                                | _initializeStep                    |
                                                                | _rejectOptPoint                    |
                                                                | _resolveNewOptPoint                |
                                                                | _updateConvergence                 |
                                                                | _updatePersistence                 |
                                                                | _updateSolutionExport              |
                                                                | _useRealization                    |
                                                                | amIreadyToProvideAnInput           |
                                                                | checkConvergence                   |
                                                                | finalizeSampler                    |
                                                                | flush                              |
                                                                | getInputSpecification              |
                                                                | getIteration                       |
                                                                | getSolutionExportVariableNames     |
                                                                | handleInput                        |
                                                                | incrementIteration                 |
                                                                | initialize                         |
                                                                | initializeTrajectory               |
                                                                | localFinalizeActualSampling        |
                                                                | localGenerateInput                 |
                                                                +------------------------------------+
                                                                                 .
                                                                                /_\
                                                                                 |
                                                                                 |
                                                                                 |
                                                                                 |
                                                                                 |
                                                                +------------------------------------+
                                                                |          GeneticAlgorithm          |
                                                                |------------------------------------|
                                                                | _acceptHistory                     |
                                                                | _acceptRerun                       |
                                                                | _convergenceCriteria               |
                                                                | _convergenceInfo                   |
                                                                | _crossoverInstance                 |
                                                                | _crossoverPoints                   |
                                                                | _crossoverProb                     |
                                                                | _crossoverType                     |
                                                                | _expConstr                         |
                                                                | _fitnessInstance                   |
                                                                | _fitnessType                       |
                                                                | _impConstr                         |
                                                                | _kSelection                        |
                                                                | _mutationInstance                  |
                                                                | _mutationLocs                      |
                                                                | _mutationProb                      |
                                                                | _mutationType                      |
                                                                | _nChildren                         |
                                                                | _nParents                          |
                                                                | _numOfConst                        |
                                                                | _objCoeff                          |
                                                                | _objectiveVar                      |
                                                                | _parentSelection                   |
                                                                | _parentSelectionInstance           |
                                                                | _parentSelectionType               |
                                                                | _penaltyCoeff                      |
                                                                | _populationSize                    |
                                                                | _repairInstance                    |
                                                                | _requiredPersistence               |
                                                                | _stepTracker                       |
                                                                | _submissionQueue                   |
                                                                | _survivorSelectionInstance         |
                                                                | _survivorSelectionType             |
                                                                | ahd                                |
                                                                | ahdp                               |
                                                                | batch                              |
                                                                | batchId                            |
                                                                | bestFitVal                        |
                                                                | bestPoint                          |
                                                                | constraintVals                       |
                                                                | convergenceOptions                 |
                                                                | fitness                            |
                                                                | hdsm                               |
                                                                | multiBestMinObjVals                 |
                                                                | minObjVals                       |
                                                                | popAge                             |
                                                                | population                         |
                                                                |------------------------------------|
                                                                | __init__                           |
                                                                | _addToSolutionExport               |
                                                                | _applyFunctionalConstraints        |
                                                                | _checkAcceptability                |
                                                                | _checkConvAHD                      |
                                                                | _checkConvAHDp                     |
                                                                | _checkConvHDSM                     |
                                                                | _checkConvObjective                |
                                                                | _checkForImprovement               |
                                                                | _checkFunctionalConstraints        |
                                                                | _checkImpFunctionalConstraints     |
                                                                | _collectOptPoint                   |
                                                                | _formatSolutionExportVariableNames |
                                                                | _handleExplicitConstraints         |
                                                                | _handleImplicitConstraints         |
                                                                | _rejectOptPoint                    |
                                                                | _resolveNewGeneration              |
                                                                | _submitRun                         |
                                                                | _updateConvergence                 |
                                                                | _updatePersistence                 |
                                                                | _useRealization                    |
                                                                | checkConvergence                   |
                                                                | flush                              |
                                                                | getInputSpecification              |
                                                                | getSolutionExportVariableNames     |
                                                                | handleInput                        |
                                                                | initialize                         |
                                                                | initializeTrajectory               |
                                                                | multiObjectiveConstraintHandling   |
                                                                | needDenormalized                   |
                                                                | singleObjectiveConstraintHandling  |
                                                                +------------------------------------+
"""
# External Modules----------------------------------------------------------------------------------
from collections import deque, defaultdict
import numpy as np
from scipy.special import comb
import xarray as xr
from copy import deepcopy
# External Modules End------------------------------------------------------------------------------

# Internal Modules----------------------------------------------------------------------------------
from ..utils import mathUtils, InputData, InputTypes
from ..utils.gaUtils import dataArrayToDict, datasetToDataArray
from .RavenSampled import RavenSampled
from .parentSelectors.parentSelectors import returnInstance as parentSelectionReturnInstance
from .crossOverOperators.crossovers import returnInstance as crossoversReturnInstance
from .crossOverOperators.crossovers import __crossovers as _crossovers # {name: implementation}
from .mutators.mutators import returnInstance as mutatorsReturnInstance
from .mutators.mutators import __mutators as _mutators # {name: implementation}
from .survivorSelectors.survivorSelectors import returnInstance as survivorSelectionReturnInstance
from .survivorSelection import survivorSelection
from .constraintHandling.constraintHandling import constraintHandling
from .fitness.fitness import returnInstance as fitnessReturnInstance
from .fitness import fitness as fitnessModule
from .repairOperators.repair import returnInstance as repairReturnInstance
# Internal Modules End------------------------------------------------------------------------------

class GeneticAlgorithm(RavenSampled):
  """
    This class performs Genetic Algorithm optimization ...

    The realization used for sampling contains the genes, the
    objectives and other variables. The objectives are changed to all
    be minimization problems internally by multipilying by
    self._objMult[varname].  All the variables in the realization are
    internally normalized to improve the algorithm (methods
    self.normalizeData and self.denormalizeData are used for this)

    The objective variable names are in self._objectiveVar and the
    gene (or chromosome) names are the keys in self.toBeSampled )

  """
  convergenceOptions = {'objective': r""" provides the desired value or values for the convergence criterion of the objective function
                        ($\epsilon^{obj}$). In essence this is solving the inverse problem of finding the design variable
                         at a given objective value, i.e., convergence is reached when: $$ Objective = \epsilon^{obj}$$
                         For multiobjective problems, a comma separated list of objective
                         values should be provided instead of a single value.
                        \default{1e-6}, if no criteria specified.""",
                        'AHDp': r""" provides the desired value for the Average Hausdorff Distance between populations""",
                        'AHD': r""" provides the desired value for the Hausdorff Distance between populations""",
                        'HDSM': r""" provides the desired value for the Hausdorff Distance Similarity Measure between populations.
                                     This convergence criterion is based on a normalized
                                     similarity metric that can be summurized as the normalized Hausdorff distance
                                     (with respect the domain of to population/iterations). The metric is normalized between 0 and 1,
                                     which implies that values closer to 1.0 represents a tighter convergence criterion."""}

  # Version tracking protects against formatting changes being misinterpreted in the checkpoint reload.
  _checkpointStateSchemaVersion = '2.0'

  def __init__(self):
    """
      Constructor.
      @ In, None
      @ Out, None
    """
    RavenSampled.__init__(self)
    self._parentSelection = None                                 # mechanism for parent selection
    self._convergenceCriteria = defaultdict(mathUtils.giveZero)  # names and values for convergence checks
    self._acceptHistory = {}                                     # acceptability
    self._acceptRerun = {}                                       # by traj, if True then override accept for point rerun
    self._convergenceInfo = {}                                   # by traj, the persistence and convergence information for most recent opt
    self._requiredPersistence = 0                                # consecutive persistence required to mark convergence
    self.needDenormalized()                                      # the default in all optimizers is to normalize the data which is not the case here
    self.batchId = 0
    self.popAges = None                                          # ages of current survivor population
    self.popFitVals = None                                       # fitness values of current survivor population
    self.popMinObjVals = None                                    # objective values in RAVEN minimization space
    self.popConstraintVals = None                                # constraint values of current survivor population
    self.popOffspringRowIdx = None                               # per-survivor row index into this generation's rlz (None for a carried-over parent)
    self.popAgesArray = None                                     # ages as an array for reporting
    self.prevPopInputs = None                                    # previous survivor population for convergence checks
    self._sampledPopulationInfo = {}                             # maps evaluated genotypes to their fitness, for checkpoint/restart and survivor bookkeeping
    self.population = None                                       # panda Dataset container containing the population at the beginning of each generation iteration
    self.popAge = None                                           # population age
    self.ahdp = np.nan                                           # p-Average Hausdorff Distance between populations
    self.ahd  = np.nan                                           # Hausdorff Distance between populations
    self.hdsm = np.nan                                           # Hausdorff Distance Similarity metric between populations
    self.bestPoint = None                                        # the best solution (chromosome) found among population in a specific batchId
    self.bestFitVal = None                                      # fitness value of the best solution found
    self._bestSnapshot = None                                    # cached survivor snapshot for final export alignment
    self.multiBestMinObjVals = {}                                # objective value(s) of the best solution found
    self.minObjVals = None                                     # objective values of solutions
    self._populationSize = None                                  # number of population size
    self._parentSelectionType = None                             # type of the parent selection process chosen
    self._parentSelectionInstance = None                         # instance of the parent selection process chosen
    self._nParents = None                                        # number of parents
    self._kSelection = 3                                         # number of chromosomes selected for tournament selection
    self._nChildren = None                                       # number of children
    self._crossoverType = None                                   # type of the crossover process chosen
    self._crossoverPoints = None                                 # point where crossover process will happen
    self._crossoverProb = None                                   # probability of crossover process will happen
    self._crossoverInstance = None                               # instance of the crossover process chosen
    self._mutationType = None                                    # type of the mutation process chosen
    self._mutationLocs = None                                    # point where mutation process will happen
    self._mutationProb = None                                    # probability of mutation process will happen
    self._crossoverOptions = {}                                  # optional operator settings (e.g. eta for sbxCrossover)
    self._mutationOptions = {}                                   # optional operator settings (e.g. eta for polynomialMutator)
    self._mutationInstance = None                                # instance of the mutation process chosen
    self._survivorSelectionType = None                           # type of the survivor selection process chosen
    self._survivorSelectionInstance = None                       # instance of the survivor selection process chosen
    self._elitism = 0                                            # number of top-fitness individuals guaranteed to survive, applied after survivorSelection
    self._fitnessType = None                                     # type of the fitness calculation chosen
    self._objCoeff = None                                        # weight coefficients of objectives for fitness calculation
    self._objectiveVar = None                                    # objective variable names
    self._penaltyCoeff = None                                    # weight coefficients corresponding to constraints and objectives for fitness calculation
    self._scale = None                                           # logistic fitness: <scale> multiplier of the objective(s)
    self._shift = None                                           # logistic fitness: <shift> of the objective(s)
    self._fitnessInstance = None                                 # instance of fitness
    self._repairInstance = None                                  # instance of repair
    self._normalizeFitness = False

  ##########################
  # Initialization Methods #
  ##########################

  @classmethod
  def getInputSpecification(cls):
    """
      Method to get a reference to a class that specifies the input data for class cls.
      @ In, cls, the class for which we are retrieving the specification
      @ Out, specs, InputData.ParameterInput, class to use for specifying input of cls.
    """
    specs = super(GeneticAlgorithm, cls).getInputSpecification()
    objective = specs.popSub('objective')
    objective.description = r"""Name of the objective variable(s) (or ``objective function'') that should be optimized
        (minimized or maximized). \xmlNode{GeneticAlgorithm} takes a single objective; for two or more objectives use
        \xmlNode{MultiObjectiveGeneticAlgorithm}."""
    specs.addSub(objective)
    implicitConstraint = specs.popSub('ImplicitConstraint')
    implicitConstraint.description = r"""name of \xmlNode{Function} which contains implicit constraints of the Model. From a practical
              point of view, this XML node must contain the name of a function defined in the \xmlNode{Functions}
              block (see Section~\ref{sec:functions}). This external function must contain a method called
              ``implicitConstraint'', which returns a float value which should
        be less than zero when the constraint is violated."""
    specs.addSub(implicitConstraint)
    specs.description = r"""The \xmlNode{GeneticAlgorithm} is a metaheuristic optimization technique inspired by the principles
                            of natural selection and genetics. Introduced by John Holland in the 1960s, GA mimics the process of
                            biological evolution to solve complex optimization and search problems. They operate by maintaining a population of
                            potential solutions represented as arrays of fixed length variables (genes), and each such array is called a chromosome.
                            These solutions undergo iterative refinement through processes such as mutation, crossover, and survivor selection. Mutation involves randomly altering certain genes within
                            individual solutions, introducing diversity into the population and enabling exploration of new regions in the solution space.
                            Crossover, on the other hand, mimics genetic recombination by exchanging genetic material between two parent solutions to create
                            offspring with combined traits. Survivor selection determines which solutions will advance to the next generation based on
                            their fitness -- how well they perform in solving the problem at hand. Solutions with higher fitness scores are more likely to
                            survive and reproduce, passing their genetic material to subsequent generations. This iterative process continues
                            until a stopping criterion is met, typically when a satisfactory solution is found or after a predetermined number of generations.
                            More information can be found in:\\\\

                            Holland, John H. ``Genetic algorithms.'' Scientific American 267.1 (1992): 66-73.\\\\

                            Internally, the GA stores \texttt{minObjVals} as objective values transformed into RAVEN's minimization convention:
                            objectives declared as \texttt{min} are unchanged, while objectives declared as \texttt{max} are multiplied by -1
                            before fitness calculations and convergence checks. Exported objective values use the requested convention.\\

                            \xmlNode{GeneticAlgorithm} solves single-objective problems. For two or more objectives use
                            \xmlNode{MultiObjectiveGeneticAlgorithm} (NSGA-II), described below."""

    # GA Params
    GAparams = InputData.parameterInputFactory('GAparams', strictMode=True,
        printPriority=108,
        descr=r""" """)
    # Population Size
    populationSize = InputData.parameterInputFactory('populationSize', strictMode=True,
        contentType=InputTypes.IntegerType,
        printPriority=108,
        descr=r"""The number of chromosomes in each population.""")
    GAparams.addSub(populationSize)

    #NOTE An indicator saying whather GA will handle constraint hardly or softly will be upgraded later @JunyungKim
    # Parent Selection
    parentSelection = InputData.parameterInputFactory('parentSelection', strictMode=True,
        contentType=InputTypes.makeEnumType('parentSelection','parentSelectionType',['rouletteWheel','tournamentSelection','rankSelection','randomMating']),
        printPriority=108,
        descr=r"""A node containing the criterion based on which the parents are selected. This can be a fitness proportional selection for all methods.
                  The number of parents (i.e., nParents) is computed such that the population size is kept constant. \\\\
                  $nParents = ceil(\frac{1 + \sqrt{1+4*popSize}}{2})$. \\\\
                  The number of children (i.e., nChildren) is computed by \\\\
                  $nChildren = 2 \times {nParents \choose 2} = nParents \times (nParents-1) = popSize$ \\\\
                  This will result in a popSize a little larger than the initial one, and the excessive children will be later thrawn away and only the first popSize child will be kept. \\\\
                  You can choose these options for parentSelection:
                      \begin{itemize}
                          \item \textit{rouletteWheel} - fitness-proportionate selection: each chromosome is chosen with
                          probability proportional to its fitness. If any fitness is negative, the fitness is first shifted
                          by its minimum ($f - \min f$), so the fittest chromosome always has the largest probability; if
                          every fitness is equal, all chromosomes are equally likely.
                          \item \textit{tournamentSelection} - \xmlNode{kSelection} chromosomes are drawn from the population
                          without replacement to compete in a tournament, and the fittest of them is selected for reproduction.
                          Each parent slot runs its own tournament, so one chromosome can be selected for several slots.
                          \item \textit{rankSelection} - linear ranking: chromosomes are ranked by fitness, from 1 (worst) to
                          $popSize$ (best), and chosen with probability proportional to their rank. Only the order of the
                          fitness values matters, not their scale; equal fitness values share their average rank.
                          \item \textit{randomMating} - every parent is drawn uniformly at random from the population, with
                          no selection pressure. This is the mating of NSGA-III (Deb and Jain, 2014), which keeps diversity
                          in its survival step instead; \xmlNode{MultiObjectiveGeneticAlgorithm} with type NSGA-III always
                          uses it.
                      \end{itemize}
                  """)
    GAparams.addSub(parentSelection)

    # Reproduction
    reproduction = InputData.parameterInputFactory('reproduction', strictMode=True,
        printPriority=108,
        descr=r"""a node containing the reproduction methods. This accepts subnodes that specifies the types of crossover and mutation. """)
    # 0.  k-selectionNumber of Parents
    kSelection = InputData.parameterInputFactory('kSelection', strictMode=True,
        contentType=InputTypes.IntegerType,
        printPriority=108,
        descr=r"""Number of chromosomes that compete in each tournament of \textit{tournamentSelection}. It cannot
        exceed \xmlNode{populationSize}. \default{3}""")
    reproduction.addSub(kSelection)
    # 1.  Crossover
    crossover = InputData.parameterInputFactory('crossover', strictMode=True,
        contentType=InputTypes.StringType,
        printPriority=108,
        descr=r"""a subnode containing the implemented crossover mechanisms. You can choose one of the crossover options listed below:
                  \begin{itemize}
                    \item \textit{onePointCrossover} - It selects a random crossover point along the chromosome of parent individuals and swapping the genetic material beyond that point to create offspring.
                    \item \textit{twoPointsCrossover} - It selects two random crossover points along the chromosome of parent individuals and swapping the genetic material beyond that point to create offspring.
                    \item \textit{uniformCrossover} - It randomly selects genes from two parent chromosomes with equal probability, creating offspring by exchanging genes at corresponding positions.
                    \item \textit{sbxCrossover} - Simulated Binary Crossover (Deb \& Agrawal, 1995) for real-valued variables; produces offspring distributed around the parents within the variable bounds, controlled by a distribution index. Recommended for continuous multi-objective problems.
                  \end{itemize}""")
    crossover.addParam("type",
                       InputTypes.makeEnumType('crossover','crossoverType',list(_crossovers)),
                       True,
                       descr="type of crossover operation to be used. See the list of options above.")
    crossoverPoint = InputData.parameterInputFactory('points', strictMode=True,
        contentType=InputTypes.IntegerListType,
        printPriority=108,
        descr=r""" point/gene(s) at which crossover will occur.""")
    crossover.addSub(crossoverPoint)
    crossoverProbability = InputData.parameterInputFactory('crossoverProb', strictMode=True,
                                                           contentType=InputTypes.FloatOrStringType,
                                                           printPriority=108,
                                                           descr=r""" The probability governing the crossover step, i.e., the probability that if exceeded crossover will occur.""")
    crossoverProbability.addParam("type", InputTypes.makeEnumType('crossoverProbability','crossoverProbabilityType',['static','adaptive']), False,
                       descr="type of crossover operation to be used (e.g., static,adaptive)")
    crossover.addSub(crossoverProbability)
    crossoverEta = InputData.parameterInputFactory('eta', strictMode=True,
        contentType=InputTypes.FloatType,
        printPriority=108,
        descr=r"""distribution index $\eta$ of \textit{sbxCrossover}: larger values keep the children closer to
        their parents. Ignored by the other crossover types. Deb and Jain (2014) use 30 for NSGA-III.
        \default{15}""")
    crossover.addSub(crossoverEta)
    crossoverProbVar = InputData.parameterInputFactory('probVar', strictMode=True,
        contentType=InputTypes.FloatType,
        printPriority=108,
        descr=r"""for \textit{sbxCrossover}, the probability that each gene of a crossed pair is recombined;
        the other genes pass to the children unchanged. Deb's reference SBX uses 0.5, which matters on
        problems with many variables. Ignored by the other crossover types. \default{1.0}""")
    crossover.addSub(crossoverProbVar)
    reproduction.addSub(crossover)
    # 2.  Mutation
    mutation = InputData.parameterInputFactory('mutation', strictMode=True,
        contentType=InputTypes.StringType,
        printPriority=108,
        descr=r"""a subnode containing the implemented mutation mechanisms. You can choose one of the mutation options listed below:
                \begin{itemize}
                  \item \textit{swapMutator} - It randomly selects two genes within an chromosome and swaps their positions.
                  \item \textit{scrambleMutator} - It randomly selects a subset of genes within an chromosome and shuffles their positions.
                  \item \textit{inversionMutator} - It selects a contiguous subset of genes within an chromosome and reverses their order.
                  \item \textit{bitFlipMutator} - It randomly selects genes within an chromosome and flips their values.
                  \item \textit{randomMutator} - It randomly selects a gene within an chromosome and mutates the gene.
                  \item \textit{polynomialMutator} - Polynomial mutation (Deb \& Goyal, 1996) for real-valued variables; perturbs a gene by a bounded, polynomial-distributed step controlled by a distribution index. Recommended for continuous multi-objective problems, paired with sbxCrossover.
                \end{itemize} """)
    mutation.addParam("type",
                      InputTypes.makeEnumType('mutation','mutationType',list(_mutators)),
                      True,
                      descr="type of mutation operation to be used. See the list of options above.")
    mutationLocs = InputData.parameterInputFactory('locs', strictMode=True,
        contentType=InputTypes.IntegerListType,
        printPriority=108,
        descr=r""" locations at which mutation will occur.""")
    mutation.addSub(mutationLocs)
    mutationProbability = InputData.parameterInputFactory('mutationProb', strictMode=True,
        contentType=InputTypes.FloatOrStringType,
        printPriority=108,
        descr=r""" The probability governing the mutation step, i.e., the probability that if exceeded mutation will occur.""")
    mutationProbability.addParam("type", InputTypes.makeEnumType('mutationProbability','mutationProbabilityType',['static','adaptive']), False,
                       descr="type of mutation probability operation to be used (e.g., static, adaptive)")
    mutation.addSub(mutationProbability)
    mutationEta = InputData.parameterInputFactory('eta', strictMode=True,
        contentType=InputTypes.FloatType,
        printPriority=108,
        descr=r"""distribution index $\eta$ of \textit{polynomialMutator}: larger values give smaller
        perturbations. Ignored by the other mutation types. Deb and Jain (2014) use 20. \default{20}""")
    mutation.addSub(mutationEta)
    reproduction.addSub(mutation)
    GAparams.addSub(reproduction)

    # Survivor Selection
    survivorSelection = InputData.parameterInputFactory('survivorSelection', strictMode=True,
        contentType=InputTypes.makeEnumType('survivorSelection','survivalSelectionType',['fitnessBased','ageBased','rankNcrowdingBased']),
        printPriority=108,
        descr=r"""a subnode containing the implemented survivor selection mechanisms. You can choose one of the survivor selection options listed below:
                  \begin{itemize}
                    \item \textit{fitnessBased} - Individuals with higher fitness scores are more likely to be selected to survive and
                    proceed to the next generation.
                    \item \textit{ageBased} - Individuals are selected for survival based on their age or generation, with older individuals being prioritized
                    for retention.
                    \item \textit{rankNcrowdingBased} - the multi-objective (NSGA-II) survivor selection, by non-dominated rank and
                    crowding distance. It is required by, and only valid for, \xmlNode{MultiObjectiveGeneticAlgorithm}.
                  \end{itemize}""")
    GAparams.addSub(survivorSelection)

    # Elitism (optional, independent of which survivorSelection is chosen)
    elitism = InputData.parameterInputFactory('elitism', contentType=InputTypes.IntegerType,
        strictMode=True,
        printPriority=108,
        descr=r"""Optional. The number of top-fitness individuals from the combined parent+offspring pool that
              are guaranteed a place in the next generation, regardless of what \xmlNode{survivorSelection} would
              otherwise have chosen. Applied as a final correction after \xmlNode{survivorSelection} runs, so it
              composes with either \textit{fitnessBased} or \textit{ageBased}. This is most useful with
              \textit{ageBased}, which otherwise gives no guarantee that the best point found so far survives
              age-based replacement. \textbf{Not supported} for multi-objective GAs (\xmlNode{MultiObjectiveGeneticAlgorithm},
              and therefore \textit{rankNcrowdingBased}); setting it there raises an input error. Setting it large
              relative to \xmlNode{populationSize} causes severe premature convergence, since the same top
              individuals are re-inserted every generation; a warning is raised at that point. If omitted, no
              elitism correction is applied (unchanged prior behavior). \default{0}""")
    GAparams.addSub(elitism)

    # Fitness
    fitness = InputData.parameterInputFactory('fitness', strictMode=True,
        contentType=InputTypes.StringType,
        printPriority=108,
        descr=r"""a subnode containing the implemented fitness functions.""")
    fitness.addParam("type", InputTypes.makeEnumType('fitness','fitnessType',['invLinear','feasibleFirst','logistic']),
                     True,
                     descr=r"""You can choose one of the fitness options listed below:
                  \begin{itemize}
                        \item \textit{invLinear} - It assigns fitness values inversely proportional to the individual's objective function values,
                        prioritizing solutions with lower objective function values (i.e., minimization) for selection and reproduction.\\\\
                        $fitness = -a \times obj - b \times \sum_{j=1}^{nConstraint} max(0,-penalty_{j}) $\\
                        where j represents an index of objects
                        \\

                        \item \textit{logistic} - It applies a logistic function to transform raw objective function values into fitness scores in $(0, 1)$,
                        so the fitness rises as the objective improves (decreases for \texttt{min}, increases for \texttt{max}).\\\\
                        $fitness = \frac{1}{1+e^{\pm scale\times(obj-shift)}} - \sum_{j=1}^{nConstraint} max(0,-g_{j})$\\
                        with the plus sign for \texttt{min} and the minus sign for \texttt{max}; \xmlNode{scale} and \xmlNode{shift} are set
                        below, and each constraint violation is subtracted with a fixed weight of 1 (\xmlNode{a} and \xmlNode{b} are not used).\\
                        \item \textit{feasibleFirst} - It prioritizes solutions that meet constraints by assigning higher fitness scores to feasible solutions,

                        encouraging the evolution of individuals that satisfy the problem's constraints.\\\\
                        $fitness = \left\{\begin{matrix} -obj & g_{j}(x)\geq 0 \; \forall j \\ -obj_{worst}- \Sigma_{j=1}^{J}<g_j(x)> & otherwise \\ \end{matrix}\right\}$\\
                  \end{itemize} """)
    objCoeff = InputData.parameterInputFactory('a', strictMode=True,
        contentType=InputTypes.FloatListType,
        printPriority=108,
        descr=r""" a: The weight of objective function(s). \default{list of ones}""")
    fitness.addSub(objCoeff)
    penaltyCoeff = InputData.parameterInputFactory('b', strictMode=True,
        contentType=InputTypes.FloatListType,
        printPriority=108,
        descr=r""" b: The weight of the constraint penalty for \textit{invLinear} and \textit{feasibleFirst} (\textit{logistic}
        does not use it). Give one value (applied to every objective and
        constraint), one value per constraint (shared by every objective), or one value per
        (objective, constraint) pair listed objective-major, i.e. $b_{1,1},\ldots,b_{1,n_c},b_{2,1},\ldots$, where
        $n_c$ counts both \xmlNode{Constraint} and \xmlNode{ImplicitConstraint} entries. Note that this default
        was 1.0 in earlier RAVEN versions, so constrained inputs that omit \xmlNode{b} give different results. \default{10.0}""")
    fitness.addSub(penaltyCoeff)
    scale = InputData.parameterInputFactory('scale', strictMode=False,
        contentType=InputTypes.FloatListType,
        printPriority=108,
        descr=r""" scale: in case of logistic fitness, the steepness of the logistic function for the objective(s); a larger value
        separates nearby objective values more strongly. Earlier RAVEN versions read but ignored it. \default{list of ones}""")
    fitness.addSub(scale)
    shift = InputData.parameterInputFactory('shift', strictMode=False,
        contentType=InputTypes.FloatListType,
        printPriority=108,
        descr=r""" shift: in case of logistic fitness, the objective value at which the fitness is $1/2$, in the units of the
        objective. Earlier RAVEN versions read but ignored it. \default{list of zeros}""")
    fitness.addSub(shift)
    normalizeFitness = InputData.parameterInputFactory('normalize', strictMode=False,
        contentType=InputTypes.StringType,
        printPriority=108,
        descr=r""" normalize: input and output data will be normalized prior to calculating fitness for each iteration of the optimizer. \default{zscore}""")
    fitness.addSub(normalizeFitness)
    GAparams.addSub(fitness)
    specs.addSub(GAparams)

    # convergence
    conv = InputData.parameterInputFactory('convergence', strictMode=True,
        printPriority=108,
        descr=r"""a node containing the desired convergence criteria for the optimization algorithm.
              Note that convergence is met when any one of the convergence criteria is met. If no convergence
              criteria are given, then the defaults are used.""")
    specs.addSub(conv)
    for name, descr in cls.convergenceOptions.items():
      if name != 'objective':
        conv.addSub(InputData.parameterInputFactory(name, contentType=InputTypes.FloatType,descr=descr,printPriority=108))
      else:
        conv.addSub(InputData.parameterInputFactory(name, contentType=InputTypes.FloatListType,descr=descr,printPriority=108))

    # Persistence
    conv.addSub(InputData.parameterInputFactory('persistence', contentType=InputTypes.IntegerType,
        printPriority = 109,
        descr=r"""provides the number of consecutive times convergence should be reached before a trajectory
              is considered fully converged. This helps in preventing early false convergence."""))
    specs.addSub(conv)

    return specs

  @classmethod
  def getSolutionExportVariableNames(cls):
    """
      Compiles a list of acceptable SolutionExport variable options.
      @ In, cls, the class for which we are retrieving the solution export
      @ Out, ok, dict, {varName: description} for valid solution export variable names
    """
    # cannot be determined before run-time due to variables and prefixes.
    ok = super(GeneticAlgorithm, cls).getSolutionExportVariableNames()
    new = {}
    # new = {'': 'the size of step taken in the normalized input space to arrive at each optimal point'}
    new['conv_{CONV}'] = 'status of each given convergence criteria'
    new['fitness'] = 'fitness of the current chromosome'
    new['age'] = 'age of current chromosome'
    new['batchId'] = 'Id of the batch to whom the chromosome belongs'
    new['AHDp'] = 'p-Average Hausdorff Distance between populations'
    new['AHD'] = 'Hausdorff Distance between populations'
    new['HDSM'] = 'Hausdorff Distance Similarity Measure between populations'
    new['ConstraintEvaluation_{CONSTRAINT}'] = 'Constraint function evaluation (negative if violating and positive otherwise)'
    new['FitnessEvaluation_{OBJ}'] = 'Fitness evaluation of each objective'
    ok.update(new)

    return ok

  def _warnIgnoredCrossoverOptions(self):
    """
      Warn when <crossover> sets options its type ignores: <eta> and <probVar> shape the simulated
      binary crossover (sbxCrossover) only.
      @ In, None
      @ Out, None
    """
    if self._crossoverOptions and self._crossoverType != 'sbxCrossover':
      ignored = ', '.join(f'<{key}>' for key in self._crossoverOptions)
      self.raiseAWarning(f'<crossover type="{self._crossoverType}"> ignores {ignored}; '
                         f'they apply to sbxCrossover only.')

  def handleInput(self, paramInput):
    """
      Read input specs
      @ In, paramInput, InputData.ParameterInput, parameter specs interpreted
      @ Out, None
    """
    RavenSampled.handleInput(self, paramInput)
    # Reject a multi-objective <GeneticAlgorithm> at input time, before any model is run.
    # MultiObjectiveGeneticAlgorithm (a subclass) owns multi-objective runs.
    if self._isMultiObjective and not self._canBeMultiObjective():
      self.raiseAnError(IOError, f'<GeneticAlgorithm name="{self.name}"> lists {len(self._objectiveVar)} objectives '
                        f'({", ".join(self._objectiveVar)}), but <GeneticAlgorithm> is single-objective. Use '
                        '<MultiObjectiveGeneticAlgorithm type="NSGA-II"> instead (and type="MultiObjectiveGeneticAlgorithm" '
                        'in the <Optimizer> node of <Steps>). To convert existing inputs run: '
                        'python scripts/conversionScripts/toMultiObjectiveGA.py <input.xml>')
    ####################################################################################
    # GAparams                                                                         #
    ####################################################################################
    gaParamsNode = paramInput.findFirst('GAparams')

    ####################################################################################
    # populationSize                                                                   #
    ####################################################################################
    populationSizeNode = gaParamsNode.findFirst('populationSize')
    self._populationSize = populationSizeNode.value

    ####################################################################################
    # parent selection node                                                            #
    ####################################################################################
    parentSelectionNode = gaParamsNode.findFirst('parentSelection')
    self._parentSelectionType = parentSelectionNode.value
    self._parentSelectionInstance = parentSelectionReturnInstance(self, name=parentSelectionNode.value)

    ####################################################################################
    # reproduction node                                                                #
    ####################################################################################
    reproductionNode = gaParamsNode.findFirst('reproduction')
    self._nParents = int(np.ceil(1/2 + np.sqrt(1+4*self._populationSize)/2))
    self._nChildren = int(2*comb(self._nParents,2))

    ####################################################################################
    # k-Selection node                                                                #
    ####################################################################################
    if reproductionNode.findFirst('kSelection') is not None:
      self._kSelection = reproductionNode.findFirst('kSelection').value

    ####################################################################################
    # crossover node                                                                   #
    ####################################################################################
    crossoverNode = reproductionNode.findFirst('crossover')
    self._crossoverType = crossoverNode.parameterValues['type']
    if crossoverNode.findFirst('points') is None:
      self._crossoverPoints = None
    else:
      self._crossoverPoints = crossoverNode.findFirst('points').value
    self._crossoverProb = crossoverNode.findFirst('crossoverProb').value
    self._crossoverOptions = {}
    if crossoverNode.findFirst('eta') is not None:
      self._crossoverOptions['eta'] = crossoverNode.findFirst('eta').value
    if crossoverNode.findFirst('probVar') is not None:
      probVar = crossoverNode.findFirst('probVar').value
      if not 0.0 < probVar <= 1.0:
        self.raiseAnError(IOError, f'<crossover><probVar> must be in (0, 1]; got {probVar}.')
      self._crossoverOptions['probVar'] = probVar
    self._warnIgnoredCrossoverOptions()
    self._crossoverInstance = crossoversReturnInstance(self,name = self._crossoverType)

    ####################################################################################
    # mutation node                                                                    #
    ####################################################################################
    mutationNode = reproductionNode.findFirst('mutation')
    self._mutationType = mutationNode.parameterValues['type']
    if mutationNode.findFirst('locs') is None:
      self._mutationLocs = None
    else:
      self._mutationLocs = mutationNode.findFirst('locs').value
    self._mutationProb = mutationNode.findFirst('mutationProb').value
    self._mutationOptions = {}
    if mutationNode.findFirst('eta') is not None:
      self._mutationOptions['eta'] = mutationNode.findFirst('eta').value
    self._mutationInstance = mutatorsReturnInstance(self,name = self._mutationType)

    ####################################################################################
    # survivor selection node                                                          #
    ####################################################################################
    survivorSelectionNode = gaParamsNode.findFirst('survivorSelection')
    self._survivorSelectionType = survivorSelectionNode.value
    self._survivorSelectionInstance = survivorSelectionReturnInstance(self,name = self._survivorSelectionType)
    if self._survivorSelectionType == 'rankNcrowdingBased' and not self._canBeMultiObjective():
      self.raiseAnError(IOError, '"rankNcrowdingBased" in <survivorSelection> is the multi-objective survivor selection; '
                        'use <MultiObjectiveGeneticAlgorithm type="NSGA-II"> for it, or "fitnessBased"/"ageBased" here.')
    elitismNode = gaParamsNode.findFirst('elitism')
    if elitismNode is not None:
      self._elitism = elitismNode.value
      if self._elitism < 0:
        self.raiseAnError(IOError, '<elitism> must be a non-negative integer, got {}.'.format(self._elitism))
      if self._elitism and self._isMultiObjective:
        self.raiseAnError(IOError, '<elitism> is not yet supported for multi-objective GAs (it is only applied by '
                          'singleObjSurvivorSelect, which NSGA-II/MultiObjectiveGeneticAlgorithm does not use); '
                          'remove <elitism> or set it to 0.')
      if self._elitism >= 0.5 * self._populationSize:
        self.raiseAWarning(f'<elitism>{self._elitism}</elitism> is large relative to <populationSize>'
                            f'{self._populationSize}</populationSize>; this can cause severe premature '
                            'convergence by repeatedly re-inserting the same top individuals.')

    ####################################################################################
    # fitness node                                                                     #
    ####################################################################################
    # <fitness> is REQUIRED for single-objective GA (fitness IS the selection criterion) but
    # OPTIONAL for multi-objective GA. Under multi-objective NSGA-II the survival criterion is the
    # ranking handler (see <rankingAlgorithm>), not a scalar fitness; the fitness scalar is computed
    # only for the diagnostic 'fitness' export column. When omitted in multi-objective mode we
    # default the diagnostic to 'feasibleFirst' so the export column and internal fitness plumbing
    # stay well defined; the ranking handler ignores it under constrained domination.
    fitnessNode = gaParamsNode.findFirst('fitness')
    if fitnessNode is None:
      if not self._isMultiObjective:
        self.raiseAnError(IOError, 'A <fitness> node under <GAparams> is required for single-objective '
                          'genetic algorithms, where fitness is the selection criterion, e.g. '
                          '<fitness type="invLinear"/> (or type="feasibleFirst" or "logistic").')
      self._fitnessType = 'feasibleFirst'
    else:
      self._fitnessType = fitnessNode.parameterValues['type']
      if self._fitnessType == 'logistic':
        # both are optional; None makes the logistic fall back to its documented defaults (1 and 0)
        self._scale = fitnessNode.findFirst('scale').value if fitnessNode.findFirst('scale') else None
        self._shift = fitnessNode.findFirst('shift').value if fitnessNode.findFirst('shift') else None
      else:
        self._penaltyCoeff = fitnessNode.findFirst('b').value if fitnessNode.findFirst('b') else None
        self._objCoeff = fitnessNode.findFirst('a').value if fitnessNode.findFirst('a') else None
      normalizeRaw = fitnessNode.findFirst('normalize').value if fitnessNode.findFirst('normalize') else None
      self._normalizeFitness = self._resolveNormalizeFitnessOption(normalizeRaw)
    ####################################################################################
    # constraint node                                                                  #
    ####################################################################################
    self._expConstr = self.assemblerObjects['Constraint'] if 'Constraint' in self.assemblerObjects else None
    self._impConstr = self.assemblerObjects['ImplicitConstraint'] if 'ImplicitConstraint' in self.assemblerObjects else None
    if self._expConstr is not None and self._impConstr is not None:
      self._numOfConst = len([ele for ele in self._expConstr if ele != 'Functions' if ele !='External']) + len([ele for ele in self._impConstr if ele != 'Functions' if ele !='External'])
    elif self._expConstr is None and self._impConstr is not None:
      self._numOfConst = len([ele for ele in self._impConstr if ele != 'Functions' if ele !='External'])
    elif self._expConstr is not None and self._impConstr is None:
      self._numOfConst = len([ele for ele in self._expConstr if ele != 'Functions' if ele !='External'])
    else:
      self._numOfConst = 0
    if self._penaltyCoeff is not None:
      nObj = len(self._objectiveVar)
      allowed = sorted({1, self._numOfConst, nObj * self._numOfConst} - {0})
      if len(self._penaltyCoeff) not in allowed:
        self.raiseAnError(IOError, f'<b> has {len(self._penaltyCoeff)} value(s); it must have 1 (applied to every objective and '
                          f'constraint), {self._numOfConst} (one per constraint, shared by every objective), or '
                          f'{nObj * self._numOfConst} (one per objective and '
                          f'constraint, objective-major: b_(1,1),...,b_(1,{self._numOfConst}),b_(2,1),...), with '
                          f'{nObj} objective(s) and {self._numOfConst} constraint(s) (<Constraint> plus <ImplicitConstraint>).')
    # the default <b> changed from 1.0 to 10.0; a constrained run that relies on it gives different results
    # than earlier RAVEN versions, so say so in the log
    if (self._numOfConst > 0 and self._penaltyCoeff is None and fitnessNode is not None
        and self._fitnessType in ('invLinear', 'feasibleFirst')):
      self.raiseAWarning(f'<fitness type="{self._fitnessType}"> has constraints but no <b>, so the default penalty '
                         f'b = {fitnessModule._defaultPenaltyScaling} is used. Earlier RAVEN versions defaulted to 1.0; '
                         'set <b>1.0</b> to reproduce their results.')
    self._fitnessInstance = fitnessReturnInstance(self,name = self._fitnessType)
    self._repairInstance = repairReturnInstance(self,name='replacementRepair')  # currently only replacement repair is implemented.

    ####################################################################################
    # convergence criterion node                                                       #
    ####################################################################################
    convNode = paramInput.findFirst('convergence')
    if convNode is not None:
      for sub in convNode.subparts:
        if sub.getName() == 'persistence':
          self._requiredPersistence = sub.value
        else:
          self._convergenceCriteria[sub.name] = sub.value
    if not self._convergenceCriteria:
      if self._isMultiObjective:
        # one target value cannot describe a Pareto front (and the objective check expects a value per
        # objective), so a multi-objective run without criteria runs to its generation <limit>
        self.raiseAWarning('No convergence criteria given; the run stops at the generation <limit>.')
      else:
        self.raiseAWarning('No convergence criteria given; using defaults.')
        self._convergenceCriteria['objective'] = 1e-6
    if self._requiredPersistence is None:
      self.raiseADebug('No persistence given; setting to 1.')
      self._requiredPersistence = 1

  def _recordSampledPopulation(self, offspring, offspringFitVals):
    """
      Store each evaluated chromosome's fitness, keyed by its genes. RavenSampled.finalizeSampler
      reads this to look for population members better than the tracked optimal point.
      @ In, offspring, xr.DataArray, evaluated chromosomes (chromosome x Gene)
      @ In, offspringFitVals, xr.Dataset, fitness of each chromosome, one variable per objective
      @ Out, None
    """
    if offspringFitVals is None:
      return
    fitness = offspringFitVals.to_dataarray()
    for i in range(offspring.shape[0]):
      self._sampledPopulationInfo[tuple(offspring[i].data)] = fitness[:, i]

  def _canBeMultiObjective(self):
    """
      Whether this optimizer class accepts more than one objective. The single-objective
      GeneticAlgorithm does not; MultiObjectiveGeneticAlgorithm overrides this.
      @ In, None
      @ Out, canBeMultiObjective, bool, True if multiple objectives are allowed
    """
    return False

  def initialize(self, externalSeeding=None, solutionExport=None):
    """
      This function should be called every time a clean optimizer is needed. Called before takeAstep in <Step>
      @ In, externalSeeding, int, optional, external seed
      @ In, solutionExport, DataObject, optional, a PointSet to hold the solution
      @ Out, None
    """
    RavenSampled.initialize(self, externalSeeding=externalSeeding, solutionExport=solutionExport)

    meta = ['batchId']
    self.addMetaKeys(meta)
    self.batch = self._populationSize
    if self._checkpointRestored:
      # Submission queue already populated from checkpoint state; skip initial population submission.
      self.raiseAMessage('Resuming from checkpoint; skipping initial population submission.')
      return
    if self._populationSize != len(self._initialValues):
      self.raiseAnError(IOError, f'Number of initial values provided for each variable is {len(self._initialValues)}, while the population size is {self._populationSize}')
    for _, init in enumerate(self._initialValues):
      self._submitRun(init, 0, self.getIteration(0) + 1)

  def initializeTrajectory(self, traj=None):
    """
      Handles the generation of a trajectory.
      @ In, traj, int, optional, label to use
      @ Out, traj, int, new trajectory number
    """
    traj = RavenSampled.initializeTrajectory(self)
    self._acceptHistory[traj] = deque(maxlen=self._maxHistLen)
    self._acceptRerun[traj] = False
    self._convergenceInfo[traj] = {'persistence': 0}
    for criteria in self._convergenceCriteria:
      self._convergenceInfo[traj][criteria] = False

    return traj

  def needDenormalized(self):
    """
      Determines if the currently used algorithms should be normalizing the input space or not
      @ In, None
      @ Out, needDenormalized, bool, True if normalizing should NOT be performed
    """
    # overload as needed in inheritors
    return True

  def _normalizeRealization(self, rlz, offspringConstraintVals):
    """
      Z-score normalize the objective and constraint-input variables of a realization, and
      scale the offspring constraint values by the same per-variable standard deviation, so
      fitness is computed on comparable scales. Shared by the single- and multi-objective
      flows; vectorized across realizations and constraints (no per-element Python loops).
      @ In, rlz, xr.Dataset, the evaluated batch realization
      @ In, offspringConstraintVals, xr.DataArray, (nChromosomes, nConstraints) constraint values
      @ Out, normRlz, xr.Dataset, normalized copy of rlz (rlz itself if normalization is off; the fitness
        functions only read it)
      @ Out, offspringConstraintVals, xr.DataArray, constraint values scaled by per-constraint std
    """
    if not self._normalizeFitness:
      return rlz, offspringConstraintVals
    # shallow copy: the normalized variables are assigned as new arrays below, so rlz stays unchanged
    normRlz = rlz.copy(deep=False)
    constrVarsList = self._constraintFunctions + self._impConstraintFunctions
    varsToNormalize = set(self._objectiveVar)
    for func in constrVarsList:
      varsToNormalize.update(func.parameterNames())
    self.normScores = {}
    if self._normalizeFitness == "zscore":
      for var in varsToNormalize:
        vals = rlz[var].to_dataframe().values
        mean, std = np.mean(vals), np.std(vals)
        self.normScores[var] = (mean, std)
        normalized = (rlz[var] - mean) / std
        # match legacy behavior: replace NaN (e.g. 0/0 when std==0) with 0, leave inf untouched
        normRlz[var] = normalized.where(~np.isnan(normalized), 0.0)
      if constrVarsList:
        stds = np.array([self.normScores[func.parameterNames()[0]][1] for func in constrVarsList])
        scaled = offspringConstraintVals.data / stds[np.newaxis, :]
        offspringConstraintVals.data = np.where(np.isnan(scaled), 0.0, scaled)
    return normRlz, offspringConstraintVals

  ######################################################################################
  # Run Methods                                                                        #
  ######################################################################################

  def _useRealization(self, info, rlz):
    """
      Used to feedback the collected runs into actionable items within the sampler.
      This is called by localFinalizeActualSampling, and hence should contain the main skeleton.
      Proper NSGA-II flow with ranking/CD before survivor selection
      @ In, info, dict, identifying information about the realization
      @ In, rlz, xr.Dataset, new batched realizations with EVALUATED objectives
      @ Out, None
                    +-------------------------------------------------------------+
                    |  Model evaluates Q(t) objectives [EXPENSIVE - EXTERNAL]     |
                    +----------------------+--------------------------------------+
                                           |
                                           v
                    +-------------------------------------------------------------+
                    |  _useRealization receives Q(t) with evaluated objectives    |
                    |                                                             |
                    |  +--------------------------------------------------------+ |
                    |  | PHASE 1: Process Q(t) [CHEAP - INTERNAL]               | |
                    |  |  * Extract inputs, objectives from rlz                 | |
                    |  |  * Compute constraints for Q(t)                        | |
                    |  |  * Compute fitness for Q(t)                            | |
                    |  +--------------------------------------------------------+ |
                    |                                                             |
                    |  +--------------------------------------------------------+ |
                    |  | PHASE 2: Elitist Selection [CHEAP - INTERNAL]          | |
                    |  |  * Combine: R(t) = P(t) U Q(t)                       | |
                    |  |  * Rank R(t) using constraint-domination               | |
                    |  |  * Compute CD for each front in R(t)                   | |
                    |  |  * Select best N individuals -> P(t+1)                 | |
                    |  +--------------------------------------------------------+ |
                    |                                                             |
                    |  +--------------------------------------------------------+ |
                    |  | PHASE 3: Record & Export [CHEAP - INTERNAL]            | |
                    |  |  * Extract Pareto front (rank 1) from P(t+1)           | |
                    |  |  * Check convergence (objective, AHDp, AHD, HDSM)      | |
                    |  |  * Export P(t+1) with rank/CD to solution export       | |
                    |  +--------------------------------------------------------+ |
                    |                                                             |
                    |  +--------------------------------------------------------+ |
                    |  | PHASE 4: Generate Q(t+1) [CHEAP - INTERNAL]            | |
                    |  |  * Select parents from P(t+1) using tournament         | |
                    |  |  * Crossover -> offspring                              | |
                    |  |  * Mutation -> offspring                               | |
                    |  |  * Create Q(t+1) (decision variables only)             | |
                    |  |  * Submit Q(t+1) to model                              | |
                    |  +--------------------------------------------------------+ |
                    |                                                             |
                    |  +--------------------------------------------------------+ |
                    |  | PHASE 5: Store State                                   | |
                    |  |  * Save P(t+1) as pop for next iteration               | |
                    |  |  * Save objectives, fitness, rank, CD                  | |
                    |  +--------------------------------------------------------+ |
                    +----------------------+--------------------------------------+
                                           |
                                           v
                    +-------------------------------------------------------------+
                    |  Model evaluates Q(t+1) objectives [EXPENSIVE - EXTERNAL]   |
                    +----------------------+--------------------------------------+
                                           |
                                           v
                                     (cycle repeats)
    """
    info['step'] = self.counter
    traj = info['traj']
    for t in self._activeTraj[1:]:
      self._closeTrajectory(t, 'cancel', 'Currently GA is single trajectory', 0)
    self.incrementIteration(traj)

    # ============================================================
    # PART A: Extract and Process Offspring Q(t)
    # ============================================================

    # Step 1: Extract offspring inputs (decision variables)
    offspring = datasetToDataArray(rlz, list(self.toBeSampled))

    # Step 2: Extract offspring objectives in RAVEN minimization space. Maximization
    # objectives have already been multiplied by -1 by RavenSampled.
    offspringMinObjVals = []
    for i in range(len(self._objectiveVar)):
      offspringMinObjVals.append(list(np.atleast_1d(rlz[self._objectiveVar[i]].data)))

    # Step 3: Compute constraints for offspring Q(t)
    offspringConstraintVals = constraintHandling(self, rlz, offspring, offspringMinObjVals)

    # Step 4: Normalize if requested (shared, vectorized helper)
    normRlz, offspringConstraintVals = self._normalizeRealization(rlz, offspringConstraintVals)

    # Step 5: Compute fitness for offspring Q(t)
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

    # record every evaluated chromosome with its fitness so RavenSampled.finalizeSampler can search
    # the whole population for points better than the tracked optimum
    self._recordSampledPopulation(offspring, offspringFitVals)

    if self._activeTraj:
      # ============================================================
      # PART B: Combine Populations and Perform Elitist Selection
      # ============================================================

      if self.counter > 1:
        # We have parent population P(t) from previous iteration
        # Combine P(t) U Q(t) -> R(t)

        # Single-objective survivor selection (multi-objective uses MultiObjectiveGeneticAlgorithm).
        # singleObjSurvivorSelect assigns self.population, self.popFitVals, self.popAges, and
        # self.popMinObjVals directly onto self, so there is nothing further to mirror here.
        survivorSelection.singleObjSurvivorSelect(self, info, rlz, traj,
                                                   offspring,
                                                   offspringFitVals,
                                                   offspringMinObjVals,
                                                   offspringConstraintVals)

      else:
        # ============================================================
        # First generation: Q(t) becomes P(t+1) directly
        # ============================================================
        self.population = offspring
        self.popFitVals = offspringFitVals
        self.popMinObjVals = rlz[self._objectiveVar[0]].data
        self.popAges = [0] * len(offspring)
        # the survivor selectors carry each individual's constraint row from generation 2 on; start
        # them from this population, or generation 2 pairs the parents with the offspring's rows
        self.popConstraintVals = offspringConstraintVals
        self.popOffspringRowIdx = list(range(len(offspring)))

      # ============================================================
      # PART C: Update Ages for Display
      # ============================================================

      self.popAgesArray = np.array(self.popAges)

      # ============================================================
      # PART D: Collect Best Points and Check Convergence
      # ============================================================

      # Initialize prevPopInputs on first iteration
      if not hasattr(self, 'prevPopInputs') or self.prevPopInputs is None:
        self.prevPopInputs = None

      # Single-objective: collect the single best point (multi-objective is handled in
      # MultiObjectiveGeneticAlgorithm, which overrides _useRealization).
      constraintData = getattr(self, 'popConstraintVals', None)
      if constraintData is None:
        constraintData = offspringConstraintVals

      self._collectOptPoint(rlz,
                            self.popFitVals,
                            self.popMinObjVals,
                            constraintData,
                            population=self.population)
      self._resolveNewGeneration(traj, rlz, info, self.prevPopInputs,
                                [self.popMinObjVals], self.popFitVals,
                                constraintData)

      # ============================================================
      # PART E: Parent Selection from P(t+1)
      # ============================================================

      parents = self._parentSelectionInstance(self.population,
                                              variables=list(self.toBeSampled),
                                              popFitVals=self.popFitVals,
                                              kSelection=self._kSelection,
                                              nParents=self._nParents,
                                              rank=None,
                                              crowdDistance=None,
                                              objVar=self._objectiveVar,
                                              isMultiObjective=False)

      # ============================================================
      # PART F: Reproduction (Crossover and Mutation)
      # ============================================================

      # Crossover
      childrenXover = self._crossoverInstance(parents=parents,
                                              variables=list(self.toBeSampled),
                                              crossoverProb=self._crossoverProb,
                                              points=self._crossoverPoints,
                                              distDict=self.distDict,
                                              files=self.assemblerDict['Files'], # plugin operators (e.g. PRLO) read their data files from here
                                              **self._crossoverOptions)

      # Mutation
      childrenMutated = self._mutationInstance(childrenXover, self.distDict, # positional: plugin mutators may name these offSprings/distDict
                                               locs=self._mutationLocs,
                                               mutationProb=self._mutationProb,
                                               variables=list(self.toBeSampled),
                                               files=self.assemblerDict['Files'],
                                               **self._mutationOptions)

      # ============================================================
      # PART G: Repair (if needed)
      # ============================================================

      needsRepair = False
      for chrom in range(min(self._nChildren, len(childrenMutated))):
        unique = set(childrenMutated.data[chrom, :])
        if len(childrenMutated.data[chrom,:]) != len(unique):
          for var in self.toBeSampled:
            if (hasattr(self.distDict[var], 'strategy') and
                self.distDict[var].strategy == 'withoutReplacement'):
              needsRepair = True
              break

      if needsRepair:
        children = self._repairInstance(childrenMutated, variables=list(self.toBeSampled),
                                       distInfo=self.distDict)
      else:
        children = childrenMutated

      # Truncate to population size
      children = children[:self._populationSize, :]

      daChildren = xr.DataArray(children,
                                dims=['chromosome','Gene'],
                                coords={'chromosome': np.arange(np.shape(children)[0]),
                                        'Gene': list(self.toBeSampled)})

      # ============================================================
      # PART H: Submit Children for Evaluation
      # ============================================================

      for i in range(self.batch):
        newRlz = {}
        for _, var in enumerate(self.toBeSampled.keys()):
          newRlz[var] = float(daChildren.loc[i, var].values)
        self._submitRun(newRlz, traj, self.getIteration(traj))

    # ============================================================
    # PART I: Save P(t+1) as P(t) for Next Iteration
    # ============================================================

    self.prevPopInputs = deepcopy(self.population)

  def _submitRun(self, point, traj, step, moreInfo=None):
    """
      Submits a single run with associated info to the submission queue
      @ In, point, dict, point to submit
      @ In, traj, int, trajectory identifier
      @ In, step, int, iteration number identifier
      @ In, moreInfo, dict, optional, additional run-identifying information to track
      @ Out, None
    """
    info = {}
    if moreInfo is not None:
      info.update(moreInfo)
    info.update({'traj': traj,
                  'step': step
                })
    # NOTE: Currently, GA treats explicit and implicit constraints similarly
    # while box constraints (Boundary constraints) are automatically handled via limits of the distribution
    self.raiseADebug(f'Adding run to queue: {self.denormalizeData(point)} | {info}')
    self._submissionQueue.append((point, info))

  def flush(self):
    """
      Reset Optimizer attributes to allow rerunning a workflow
      @ In, None
      @ Out, None
    """
    super().flush()
    # Use new naming convention
    self.population = None
    self.popAges = None
    self.popFitVals = None
    self.popMinObjVals = None
    self.popConstraintVals = None
    self.popOffspringRowIdx = None
    self.popAgesArray = None
    self.popAge = None
    self._bestSnapshot = None

    self.ahdp = np.nan
    self.ahd = np.nan
    self.hdsm = np.nan
    self.bestPoint = None
    self.bestFitVal = None
    self.multiBestMinObjVals = None

  # END queuing Runs
  # * * * * * * * * * * * * * * * *

  def _resolveNormalizeFitnessOption(self, raw):
    """
      Interprets the raw <normalize> node value (from <fitness>) into the internal
      representation used by _useRealization. Split out from handleInput so the parsing
      logic is directly unit-testable.
      @ In, raw, str or None, raw string value of the <normalize> node, or None if absent
      @ Out, resolved, bool or NoneType or str, False if normalization is disabled, None if
        explicitly requested as 'none', otherwise the normalization type ('zscore')
    """
    if not raw:
      return False
    if raw.lower() == 'none':
      return None #allow the user to specify NoneType in the string input
    if raw.lower() == 'true':
      return 'zscore' #default to zscore normalization
    if raw.lower() != 'zscore':
      # 'maxmin' is intentionally rejected here (not in the accepted list): it is not implemented
      # in the normalization step below, so accepting it would silently skip normalization.
      self.raiseAnError(IOError, "Requested fitness normalization type not supported. Available options include 'zscore'.")
    return 'zscore'

  @staticmethod
  def _computeZscoreNormalization(values):
    """
      Computes zscore normalization (mean/std) for an array of values, guarding against
      NaN results from a zero-std (constant) input by mapping them to 0.0. Split out so the
      normalization math is directly unit-testable.
      @ In, values, np.ndarray, raw values to normalize
      @ Out, (mean, std, normalized), tuple, the mean, std, and normalized values (np.ndarray)
    """
    mean = np.mean(values)
    std = np.std(values)
    with np.errstate(invalid='ignore', divide='ignore'):
      normalized = (np.asarray(values, dtype=float) - mean) / std
    normalized = np.where(np.isnan(normalized), 0.0, normalized)
    return mean, std, normalized.reshape(-1)

  ################
  # Checkpoint/restart hooks. The base GeneticAlgorithm serializes single-objective survivor
  # state; MultiObjectiveGeneticAlgorithm overrides these to add its multi-objective state.
  ################
  def _getCheckpointSettings(self):
    """
      Returns GA-specific configuration settings for restart validation, merged with the base class settings.
      @ In, None
      @ Out, settings, dict, configuration settings required for restart compatibility checks
    """
    settings = RavenSampled._getCheckpointSettings(self)
    settings['populationSize']   = self._populationSize
    settings['isMultiObjective'] = self._isMultiObjective
    return settings

  def _getCheckpointState(self):
    """
      Returns GA-specific runtime state merged with the base class state. Population containers
      are serialized defensively (only if already set) so a checkpoint taken before the first
      generation still round-trips.
      @ In, None
      @ Out, state, dict, serializable optimizer runtime state
    """
    state = RavenSampled._getCheckpointState(self)
    state.update({
      'population':        getattr(self, 'population', None),
      'popFitVals':        getattr(self, 'popFitVals', None),
      'popMinObjVals':     getattr(self, 'popMinObjVals', None),
      'popAges':           getattr(self, 'popAges', None),
      'popConstraintVals': getattr(self, 'popConstraintVals', None),
      'prevPopInputs':     getattr(self, 'prevPopInputs', None),
      'bestPoint':         getattr(self, 'bestPoint', None),
      'bestFitVal':        getattr(self, 'bestFitVal', None),
      '_convergenceInfo':  getattr(self, '_convergenceInfo', {}),
      '_acceptHistory':    getattr(self, '_acceptHistory', {}),
      '_acceptRerun':      getattr(self, '_acceptRerun', {}),
    })
    return state

  def _restoreCheckpointState(self, state):
    """
      Restores GA-specific runtime state, then delegates base class state restoration to super().
      @ In, state, dict, state dict previously produced by _getCheckpointState
      @ Out, None
    """
    RavenSampled._restoreCheckpointState(self, state)
    self.population        = state.get('population')
    self.popFitVals        = state.get('popFitVals')
    self.popMinObjVals     = state.get('popMinObjVals')
    self.popAges           = state.get('popAges')
    self.popConstraintVals = state.get('popConstraintVals')
    self.prevPopInputs     = state.get('prevPopInputs')
    self.bestPoint         = state.get('bestPoint')
    self.bestFitVal        = state.get('bestFitVal')
    # Trajectory-indexed dicts have int keys serialized as strings by JSON; restore them.
    self._convergenceInfo  = {int(k): v for k, v in state.get('_convergenceInfo', {}).items()}
    self._acceptHistory    = {int(k): v for k, v in state.get('_acceptHistory', {}).items()}
    self._acceptRerun      = {int(k): v for k, v in state.get('_acceptRerun', {}).items()}

  def _validateCheckpoint(self, checkpoint):
    """
      Validates GA-specific settings in the checkpoint before restore. Calls super() for base checks.
      @ In, checkpoint, dict, loaded checkpoint dict
      @ Out, None
    """
    RavenSampled._validateCheckpoint(self, checkpoint)
    # The GA state keys changed in checkpoint version 1.2; restoring an older file would silently leave
    # the population empty, so refuse it instead.
    ckptVersion = checkpoint.get('version', '0.0')
    if ckptVersion in ('1.0', '1.1'):
      self.raiseAnError(IOError,
          f'Restart file version "{ckptVersion}" was written by an earlier RAVEN genetic algorithm, whose saved '
          'state this version cannot restore. Start the run again without the restart file.')
    settings = checkpoint.get('settings', {})
    ckptPopSize = settings.get('populationSize')
    if ckptPopSize is not None and ckptPopSize != self._populationSize:
      self.raiseAnError(IOError,
          f'Restart file population size ({ckptPopSize}) does not match the current population '
          f'size ({self._populationSize}). Population size cannot change between runs.')
    ckptIsMulti = settings.get('isMultiObjective')
    if ckptIsMulti is not None and ckptIsMulti != self._isMultiObjective:
      ckptMode = 'multi-objective' if ckptIsMulti else 'single-objective'
      curMode  = 'multi-objective' if self._isMultiObjective else 'single-objective'
      self.raiseAnError(IOError,
          f'Restart file was written in {ckptMode} mode but the current configuration is '
          f'{curMode}. This setting cannot change between runs.')

  def _resolveNewGeneration(self, traj, rlz, info, pastPop, minObjVals, fitVals, constraintVals, ranks=None, CD=None):
    """
      Store a new Generation after checking convergence
      @ In, traj, int, trajectory for this new point
      @ In, rlz, dict, realized realization
      @ In, pastPop, previous population (for convergence checking)
      @ In, minObjVals, list, minimization-space objective values at each chromosome of the realization
      @ In, fitVals, xr.DataArray, fitness values at each chromosome of the realization
      @ In, constraintVals, xr.DataArray, the constraint evaluation function
      @ In, info, dict, identifying information about the realization
      @ In, ranks, xr.DataArray, optional, unused here (MultiObjectiveGeneticAlgorithm passes the ranks)
      @ In, CD, xr.DataArray, optional, unused here (MultiObjectiveGeneticAlgorithm passes the crowding distances)
    """
    self.raiseADebug(f'Trajectory {traj} iteration {info["step"]} resolving new Generation (population) ...')
    # note the collection of the opt point
    self._stepTracker[traj]['opt'] = (rlz, info)
    acceptable = 'accepted' if self.counter > 1 else 'first'
    old = pastPop  # Use pastPop parameter instead of self.population
    converged = self._updateConvergence(traj, rlz, old, acceptable)
    if converged:
      self._closeTrajectory(traj, 'converge', 'converged', self.multiBestMinObjVals)
    # NOTE: the solution export needs to be updated BEFORE we run rejectOptPoint or extend the opt
    #       point history.

    if self._writeSteps == 'every':
      self.raiseADebug("### rlz.sizes['RAVEN_sample_ID'] = {}".format(rlz.sizes['RAVEN_sample_ID']))
      # self.popOffspringRowIdx[i] is the exact rlz row that produced survivor i, set directly by
      # the survivor selector (see survivorSelectors.fitnessBased/ageBased) from the index-based
      # P(t)/Q(t) merge it already performs -- not re-derived here by matching gene values, which
      # would be ambiguous whenever two survivors share an identical chromosome.
      offspringRowIdx = getattr(self, 'popOffspringRowIdx', None)

      for i in range(rlz.sizes['RAVEN_sample_ID']):
        varList = self._solutionExport.getVars('input') + self._solutionExport.getVars('output') + list(self.toBeSampled.keys())
        # Override sampled variables with the actual survivor values
        survGenes = {}
        if hasattr(self, 'population') and self.population is not None and i < self.population.sizes.get('chromosome', 0):
          survInputs = self.population.isel(chromosome=i)
          for var in self.toBeSampled.keys():
            if 'Gene' in survInputs.coords:
              survGenes[var] = float(survInputs.sel(Gene=var).item())
            else:
              survGenes[var] = float(survInputs.loc[var].item())
        # Source output columns from the same individual as the chromosome above; fall back to
        # row i only for a carried-over parent (no rlz row this generation).
        sourceIdx = offspringRowIdx[i] if offspringRowIdx is not None and i < len(offspringRowIdx) else None
        if sourceIdx is None:
          sourceIdx = i
        rlzDict = dict((var, np.atleast_1d(rlz[var].data)[sourceIdx]) for var in set(varList) if var in rlz.data_vars)
        rlzDict.update(survGenes)
        # Override objective values with survivor objectives
        survivorObjs = np.asarray(self.popMinObjVals)
        if survivorObjs.ndim == 0:
          survivorObjs = np.asarray([survivorObjs])
        if survivorObjs.ndim == 1:
          rlzDict[self._objectiveVar[0]] = float(survivorObjs[i]) if survivorObjs.size > i else rlzDict.get(self._objectiveVar[0])
        else:
          for j, objName in enumerate(self._objectiveVar):
            rlzDict[objName] = float(survivorObjs[j, i]) if survivorObjs.shape[1] > i else rlzDict.get(objName)
        # Survivor fitness. popFitVals/popAges can be shorter than this generation's offspring batch.
        fitnessNames = list(self.popFitVals.keys()) if isinstance(self.popFitVals, xr.Dataset) else []
        if fitnessNames and i < self.popFitVals[fitnessNames[0]].data.shape[0]:
          rlzDict['fitness'] = float(self.popFitVals[fitnessNames[0]].data[i])
        elif isinstance(self.popFitVals, dict):
          firstKey = next(iter(self.popFitVals))
          if i < len(self.popFitVals[firstKey].data):
            rlzDict['fitness'] = float(self.popFitVals[firstKey].data[i])
        # Track survivor age and batchId if available
        if self.popAges is not None and i < len(self.popAges):
          rlzDict['age'] = self.popAges[i]
        rlzDict['batchId'] = self.batchId
        # Constraints. Same shrunk-population guard: constraintVals can be shorter than rlz.
        if (hasattr(constraintVals, 'coords') and 'Constraint' in constraintVals.coords
            and i < constraintVals.data.shape[0]):
          for ind, consName in enumerate(constraintVals['Constraint'].values):
            rlzDict['ConstraintEvaluation_'+consName] = constraintVals.data[i,ind]
        self._updateSolutionExport(traj, rlzDict, acceptable, None)

    # decide what to do next
    if acceptable in ['accepted', 'first']:
      # record history
      bestRlz = {}
      bestRlz[self._objectiveVar[0]] = self.multiBestMinObjVals[0]
      bestRlz['fitness'] = self.bestFitVal
      bestRlz.update(self.bestPoint)
      self._optPointHistory[traj].append((bestRlz, info))

  def _collectOptPoint(self, rlz, fitVals, minObjVals, constraintVals, population=None):
    """
      Collects the point (dict) from a realization
      @ In, rlz, xr.Dataset, realization data
      @ In, fitVals, xr.Dataset, fitness values at each chromosome of the realization
      @ In, minObjVals, list, minimization-space objective values at each chromosome of the realization
      @ In, constraintVals, xr.DataArray, constraint evaluation
      @ In, population, xr.DataArray, optional survivor population aligned with fitVals/minObjVals lists
      @ Out, point, dict, point used in this realization
    """
    selVars = list(self.toBeSampled.keys())
    # Draw the best chromosome information from the survivor population
    # instead of the raw evaluation batch so objective/fitness remain aligned.
    if population is not None:
      try:
        popArray = population.sel(Gene=selVars)
      except Exception:
        popArray = population
    else:
      popArray = datasetToDataArray(rlz, selVars)
    popArray = popArray.transpose('chromosome', 'Gene')
    geneNames = list(popArray.coords['Gene'].values)
    popMatrix = np.asarray(popArray.data, dtype=float)

    if fitVals is None:
      self.raiseAnError(RuntimeError, 'Fitness container is None while collecting optimal point.')

    objNames = self._objectiveVar if isinstance(self._objectiveVar, (list, tuple)) else [self._objectiveVar]

    # fitVals is always the xr.Dataset returned by the fitness operator (self.popFitVals),
    # so the objective's fitness column is read directly without container type-dispatch.
    fitValsScalar = np.atleast_1d(np.asarray(fitVals[objNames[0]].data, dtype=float))

    if constraintVals is None:
      constraintValsArray = np.zeros((popMatrix.shape[0], 0))
      constraintNames = []
    else:
      constraintValsArray = np.atleast_2d(constraintVals.data)
      constraintNames = constraintVals.coords['Constraint'].values if 'Constraint' in constraintVals.coords else []
    bestIdx = int(np.argmax(fitValsScalar))

    point = {gene: float(popMatrix[bestIdx, idx]) for idx, gene in enumerate(geneNames)}

    # Capture any additional variables (typically model outputs) associated with the best chromosome.
    extraVars = []
    if hasattr(self, '_solutionExport') and self._solutionExport is not None:
      extraVars = [var for var in self._solutionExport.getVars('output') if var not in point]
    def matchRealizationIndex():
      """
      matchRealizationIndex method.
      @ Out, None.
      """
      if not isinstance(rlz, xr.Dataset):
        return None
      try:
        genesForMatch = [gene for gene in geneNames if gene in rlz.data_vars]
        if not genesForMatch:
          return None
        rlzGeneArray = datasetToDataArray(rlz, genesForMatch)
      except Exception:
        return None
      rlzMatrix = np.asarray(rlzGeneArray.data, dtype=float)
      target = np.asarray([point[gene] for gene in rlzGeneArray.coords['Gene'].values], dtype=float)
      if rlzMatrix.ndim != 2 or target.size != rlzMatrix.shape[1]:
        return None
      matches = np.where(np.all(np.isclose(rlzMatrix, target[np.newaxis, :], rtol=1e-9, atol=1e-12), axis=1))[0]
      return int(matches[0]) if matches.size else None
    bestRlzIdx = matchRealizationIndex()
    candidateIdx = bestRlzIdx if bestRlzIdx is not None else bestIdx
    if extraVars and candidateIdx is not None:
      for var in extraVars:
        if var not in rlz.data_vars:
          continue
        data = rlz[var].data
        array = np.asarray(data)
        if array.ndim == 0:
          value = array.item()
        else:
          if candidateIdx >= array.shape[0]:
            continue
          value = np.take(array, candidateIdx, axis=0)
          if isinstance(value, np.ndarray) and value.size == 1:
            value = value.item()
          elif isinstance(value, np.generic):
            value = value.item()
        point[var] = value

    constraintValsOfBest = {}
    if constraintValsArray.shape[1] > 0:
      for ind, consName in enumerate(constraintNames):
        constraintValsOfBest[f'ConstraintEvaluation_{consName}'] = float(constraintValsArray[bestIdx, ind])

    objectiveArray = np.asarray(minObjVals, dtype=float)
    if objectiveArray.ndim == 1:
      currentObj = float(objectiveArray[bestIdx])
    else:
      objectiveArray = np.atleast_2d(objectiveArray)
      if objectiveArray.shape[0] == 1:
        currentObj = float(objectiveArray[0, bestIdx])
      else:
        currentObj = float(objectiveArray[:, bestIdx][0])

    currentFit = float(fitValsScalar[bestIdx])

    if self.counter == 1:
      point.update(constraintValsOfBest)
      point['fitness'] = currentFit
      self.bestPoint = point
      self.bestFitVal = currentFit
      self.multiBestMinObjVals = np.array([currentObj])
      snapshot = {var: point[var] for var in geneNames}
      if hasattr(self, '_solutionExport') and self._solutionExport is not None:
        for outVar in self._solutionExport.getVars('output'):
          if outVar in point:
            snapshot[outVar] = point[outVar]
      snapshot.update(constraintValsOfBest)
      snapshot['fitness'] = currentFit
      snapshot['objective'] = currentObj
      snapshot['batchId'] = self.batchId
      if self.popAges is not None and len(self.popAges) > bestIdx:
        snapshot['age'] = self.popAges[bestIdx]
      self._bestSnapshot = snapshot.copy()
    # Fitness is the single-objective selection criterion and already carries the constraint penalty, so
    # it alone decides the incumbent. Also requiring a lower raw objective (as earlier versions did) let an
    # infeasible point with a very good objective stay the reported optimum forever, because no feasible
    # point could beat its raw objective.
    # A tie keeps the incumbent's place but refreshes its record (age, batch), as earlier versions did.
    elif currentFit > self.bestFitVal or (currentFit == self.bestFitVal and currentObj <= self.multiBestMinObjVals[0]):
      point.update(constraintValsOfBest)
      point['fitness'] = currentFit
      self.bestPoint = point
      self.bestFitVal = currentFit
      self.multiBestMinObjVals = np.array([currentObj])
      snapshot = {var: point[var] for var in geneNames}
      if hasattr(self, '_solutionExport') and self._solutionExport is not None:
        for outVar in self._solutionExport.getVars('output'):
          if outVar in point:
            snapshot[outVar] = point[outVar]
      snapshot.update(constraintValsOfBest)
      snapshot['fitness'] = currentFit
      snapshot['objective'] = currentObj
      snapshot['batchId'] = self.batchId
      if self.popAges is not None and len(self.popAges) > bestIdx:
        snapshot['age'] = self.popAges[bestIdx]
      self._bestSnapshot = snapshot.copy()

    return point

  def _checkAcceptability(self, traj):
    """
      This is an abstract method for all RavenSampled Optimizer, whereas for GA all children are accepted
      @ In, traj, int, identifier
    """
    return

  def checkConvergence(self, traj, new, old):
    """
      Check for trajectory convergence
      @ In, traj, int, trajectory to consider
      @ In, new, xr.DataSet, new children realization
      @ In, old, xr.DataArray, old population
      @ Out, any(convs.values()), bool, True of any of the convergence criteria was reached
      @ Out, convs, dict, on the form convs[conv] = bool, where conv is in self._convergenceCriteria
    """
    convs = {}
    for conv in self._convergenceCriteria:
      fName = conv[:1].upper() + conv[1:]
      # get function from lookup
      f = getattr(self, f'_checkConv{fName}')
      # check convergence function
      okay = f(traj, new=new, old=old)
      # store and update
      convs[conv] = okay
    return any(convs.values()), convs

  def _checkConvObjective(self, traj, **kwargs):
    """
      Checks whether the objective(s) have reached the user-specified target value(s).
      Unlike GradientDescent/SimulatedAnnealing (whose <objective> is a change tolerance),
      the GA <objective> criterion is a goal / inverse-problem target: convergence is declared
      when each objective exactly equals its requested value (see the <objective> manual entry).
      @ In, traj, int, trajectory identifier
      @ In, kwargs, dict, dictionary of parameters for convergence criteria
      @ Out, converged, bool, convergence state
    """
    # _optPointHistory is used to check that we run the algorithm one step
    if len(self._optPointHistory[traj]) < 2:
      return False
    # An alternative was to use:
    # o1, _ = self._optPointHistory[traj][-1]
    # but that will only search the "best points" so is slower at finding
    # one that matches the objective.
    o1 = kwargs['new']
    for j in range(len(np.atleast_1d(o1[self._objectiveVar[0]]))):
      converged = True
      bestObjective = []
      for i,objVar in enumerate(self._objectiveVar):
        currentObj = np.atleast_1d(o1[objVar])[j]*self._objMult[objVar]
        bestObjective.append(currentObj*self._objMult[objVar])
        converged = (currentObj == self._convergenceCriteria['objective'][i]) and converged
      if converged:
        self.multiBestMinObjVals = np.array([bestObjective])
        return converged
    return converged

  def _checkConvAHDp(self, traj, **kwargs):
    """
      Computes the Average Hausdorff Distance as the termination criteria
      @ In, traj, int, trajectory identifier
      @ In, kwargs, dict, dictionary of parameters for AHDp termination criteria:
            old, np.array, old generation
            new, np.array, new generation
            p, float or integer, Minkowski norm order, (default 3)
      @ Out, converged, bool, convergence state
    """
    old = kwargs['old'].data
    new = datasetToDataArray(kwargs['new'], list(self.toBeSampled)).data
    if ('p' not in kwargs or kwargs['p'] is None):
      p = 3
    else:
      p = kwargs['p']
    ahdp = mathUtils.averageHausdorffDistanceP(old, new, p)
    self.ahdp = ahdp
    converged = (ahdp <= self._convergenceCriteria['AHDp'])
    self.raiseADebug(self.convFormat.format(name='AHDp',
                                            conv=str(converged),
                                            got=ahdp,
                                            req=self._convergenceCriteria['AHDp']))

    return converged

  def _checkConvAHD(self, traj, **kwargs):
    """
      Computes the Hausdorff Distance as the termination criteria
      @ In, traj, int, trajectory identifier
      @ In, kwargs, dict, dictionary of parameters for AHDp termination criteria:
            old, np.array, old generation
            new, np.array, new generation
      @ Out, converged, bool, convergence state
    """
    old = kwargs['old'].data
    new = datasetToDataArray(kwargs['new'], list(self.toBeSampled)).data
    ahd = mathUtils.averageHausdorffDistance(old, new)
    self.ahd = ahd
    converged = (ahd < self._convergenceCriteria['AHD'])
    self.raiseADebug(self.convFormat.format(name='AHD',
                                            conv=str(converged),
                                            got=ahd,
                                            req=self._convergenceCriteria['AHD']))

    return converged

  def _checkConvHDSM(self, traj, **kwargs):
    """
      Computes the Hausdorff Distance Similarity Metric as the termination criteria
      @ In, traj, int, trajectory identifier
      @ In, kwargs, dict, dictionary of parameters for SAHDp termination criteria:
            old, np.array, old generation
            new, np.array, new generation
      @ Out, converged, bool, convergence state
    """
    old = kwargs['old'].data
    new = datasetToDataArray(kwargs['new'], list(self.toBeSampled)).data
    self.hdsm = mathUtils.hausdorffDistanceSimilarityMeasure(old, new)
    converged = (self.hdsm >= self._convergenceCriteria['HDSM'])
    self.raiseADebug(self.convFormat.format(name='HDSM',
                                            conv=str(converged),
                                            got= self.hdsm,
                                            req=self._convergenceCriteria['HDSM']))

    return converged


  def _updateConvergence(self, traj, new, old, acceptable):
    """
      Updates convergence information for trajectory
      @ In, traj, int, identifier
      @ In, new, xr.DataSet, new children
      @ In, old, xr.DataArray, old population
      @ In, acceptable, str, condition of new point
      @ Out, converged, bool, True if converged on ANY criteria
    """
    # NOTE we have multiple "if acceptable" trees here, as we need to update soln export regardless
    if acceptable == 'accepted':
      self.raiseADebug(f'Convergence Check for Trajectory {traj}:')
      # check convergence
      converged, convDict = self.checkConvergence(traj, new, old)
    else:
      converged = False
      convDict = dict((var, False) for var in self._convergenceInfo[traj])
    self._convergenceInfo[traj].update(convDict)
    return converged

  def _updatePersistence(self, traj, converged, minObjVal):
    """
      Update persistence tracking state variables
      @ In, traj, int, identifier
      @ In, converged, bool, convergence check result
      @ In, minObjVal, float, new minimization-space objective value
      @ Out, None
    """
    # This is not required for the genetic algorithms as it's handled in the probabilistic acceptance criteria
    # But since it is an abstract method it has to exist
    return

  def _checkForImprovement(self, new, old):
    """
      Determine if the new value is sufficient improved over the old.
      @ In, new, float, new optimization value
      @ In, old, float, previous optimization value
      @ Out, improved, bool, True if "sufficiently" improved or False if not.
    """
    # This is not required for the genetic algorithms as it's handled in the probabilistic acceptance criteria
    # But since it is an abstract method it has to exist
    return

  def _rejectOptPoint(self, traj, info, old):
    """
      Having rejected the suggested opt point, take actions so we can move forward
      @ In, traj, int, identifier
      @ In, info, dict, meta information about the opt point
      @ In, old, dict, previous optimal point (to resubmit)
    """
    return

  ###############################
  # Constraint Handling         #
  ###############################
  def _handleExplicitConstraints(self, point, constraint):
    """
      Computes explicit (i.e. input-based) constraints
      @ In, point, xr.DataArray, the DataArray containing the chromosome (point)
      @ In, constraint, external function, explicit constraint function
      @ out, g, float, the value g_j(x) is the value of the constraint function number j when fed with the chromosome (point)
                if $g_j(x)<0$, then the constraint is violated
    """
    return self._applyFunctionalConstraints(point, constraint)

  def _handleImplicitConstraints(self, point, opt,constraint):
    """
      Computes implicit (i.e. output- or output-input-based) constraints
      @ In, point, xr.DataArray, the DataArray containing the chromosome (point)
      @ In, opt, float, the objective value at this chromosome (point)
      @ In, constraint, external function, implicit constraint function
      @ out, g, float,the value g_j(x) is the value of the constraint function number j when fed with the chromosome (point)
                if $g_j(x)<0$, then the constraint is violated
    """
    return self._checkImpFunctionalConstraints(point, opt, constraint)

  def _applyFunctionalConstraints(self, point, constraint):
    """
      fixes functional constraints of variables in "point" -> DENORMED point expected!
      @ In, point, xr.DataArray, the dataArray containing potential point to apply constraints to
      @ In, constraint, external function, constraint function
      @ out, g, float, the value g_j(x) is the value of the constraint function number j when fed with the chromosome (point)
                if $g_j(x)<0$, then the constraint is violated
    """
    # are we violating functional constraints?
    return self._checkFunctionalConstraints(point, constraint)

  def _checkFunctionalConstraints(self, point, constraint):
    """
      evaluates the provided constraint at the provided point
      @ In, point, dict, the dictionary containing the chromosome (point)
      @ In, constraint, external function, explicit constraint function
      @ out, g, float, the value g_j(x) is the value of the constraint function number j when fed with the chromosome (point)
                if $g_j(x)<0$, then the constraint is violated
    """
    inputs = dataArrayToDict(point)
    inputs.update(self.constants)
    g = constraint.evaluate('constrain', inputs)

    return g

  def _checkImpFunctionalConstraints(self, point, opt, impConstraint):
    """
      evaluates the provided implicit constraint at the provided point
      @ In, point, dict, the dictionary containing the chromosome (point)
      @ In, opt, dict, the dictionary containing the chromosome (point)
      @ In, impConstraint, external function, implicit constraint function
      @ out, g, float, the value g_j(x, objVar) is the value of the constraint function number j when fed with the chromosome (point)
                if $g_j(x, objVar)<0$, then the constraint is violated
    """
    inputs = dataArrayToDict(point)
    inputs.update(self.constants)
    inputs.update(opt)

    g = impConstraint.evaluate('implicitConstraint', inputs)

    return g
  ###############################
  # END constraint handling     #
  ###############################
  def _updateSolutionExport(self, traj, rlz, acceptable, rejectReason):
    """
      Ensure solution export rows stay synchronized after the GA refactor.
      In particular, the single-objective 'final' row needs the same source
      values used for every accepted iteration to keep objective/fitness aligned.
      @ In, traj, int, trajectory which should be written
      @ In, rlz, dict, collected point
      @ In, acceptable, bool, acceptability of opt point
      @ In, rejectReason, str, reject reason of opt point, or return None if accepted
      @ Out, None
    """
    if not self._isMultiObjective and acceptable == 'final':
      rlz = self._composeFinalRealization(rlz)
    super(GeneticAlgorithm, self)._updateSolutionExport(traj, rlz, acceptable, rejectReason)

  def _composeFinalRealization(self, rlz):
    """
      Build the realization used for the final solution export so that the
      objective, fitness, decision variables, and constraint metrics match the
      aligned values written for intermediary accepted iterations.
      @ In, rlz, dict, collected point to be augmented for the final export row
      @ Out, finalRlz, dict, realization with best-point values aligned for export
    """
    finalRlz = dict(rlz)
    # carry over the best decision variables and constraint evaluations
    bestIdx = self._matchBestChromosomeIndex()
    if bestIdx is None:
      bestIdx = self._inferBestIndexFromObjective()

    if self._bestSnapshot:
      for var in self.toBeSampled:
        if var in self._bestSnapshot:
          finalRlz[var] = self._bestSnapshot[var]
      for key, val in self._bestSnapshot.items():
        if key.startswith('ConstraintEvaluation_'):
          finalRlz[key] = val
      if hasattr(self, '_solutionExport') and self._solutionExport is not None:
        for outVar in self._solutionExport.getVars('output'):
          if outVar in self._bestSnapshot:
            finalRlz[outVar] = self._bestSnapshot[outVar]
      if 'objective' in self._bestSnapshot:
        finalRlz[self._objectiveVar[0]] = self._bestSnapshot['objective']
      if 'fitness' in self._bestSnapshot:
        finalRlz['fitness'] = self._bestSnapshot['fitness']
      if 'age' in self._bestSnapshot:
        finalRlz['age'] = self._bestSnapshot['age']
      if 'batchId' in self._bestSnapshot:
        finalRlz['batchId'] = self._bestSnapshot['batchId']
    elif isinstance(self.bestPoint, dict):
      for key, val in self.bestPoint.items():
        if key.startswith('ConstraintEvaluation_'):
          finalRlz[key] = val

    # objective value and fitness are stored separately from the population
    if self.multiBestMinObjVals is not None and 'objective' not in (self._bestSnapshot or {}):
      finalRlz[self._objectiveVar[0]] = float(np.atleast_1d(self.multiBestMinObjVals)[0])
    if self.bestFitVal is not None and 'fitness' not in (self._bestSnapshot or {}):
      finalRlz['fitness'] = float(np.atleast_1d(self.bestFitVal)[0])

    # Overwrite decision variables using the survivor record to keep them
    # consistent with the recorded objective/fitness.
    if bestIdx is not None and hasattr(self, 'population') and self.population is not None:
      for var in self.toBeSampled:
        try:
          arr = np.asarray(self.population.sel(Gene=var))
          finalRlz[var] = float(np.atleast_1d(arr)[bestIdx])
        except Exception:
          if var in self.bestPoint:
            finalRlz[var] = self.bestPoint[var]
    elif isinstance(self.bestPoint, dict):
      for var in self.toBeSampled:
        if var in self.bestPoint:
          finalRlz[var] = self.bestPoint[var]

    # include survivor age information if we can match the stored best point.
    # The best snapshot, when present, already carries the age captured at the
    # generation the incumbent was recorded; do not overwrite it here. Only fill
    # the age in when the snapshot did not supply one.
    if 'age' not in (self._bestSnapshot or {}):
      if bestIdx is not None and self.popAges:
        finalRlz['age'] = self.popAges[bestIdx]
      else:
        finalRlz['age'] = 0

    finalRlz['batchId'] = self.batchId
    return finalRlz

  def _matchBestChromosomeIndex(self):
    """
      Locate the index of the stored best chromosome within the current mating
      population so we can recover metadata such as age for the final export.
      @ In, None
      @ Out, _matchBestChromosomeIndex, int or None, index of the best chromosome in the
        current population, or None if it cannot be matched
    """
    if not hasattr(self, 'population') or self.population is None:
      return None
    genes = list(self.toBeSampled.keys())
    try:
      popDA = self.population.sel(Gene=genes).transpose('chromosome', 'Gene')
    except Exception:
      popDA = self.population.transpose('chromosome', 'Gene')
    popMatrix = np.asarray(popDA)
    if popMatrix.ndim != 2 or not popMatrix.size:
      return None
    targetVals = []
    for gene in genes:
      if gene not in self.bestPoint:
        return None
      targetVals.append(float(self.bestPoint[gene]))
    target = np.asarray(targetVals, dtype=float)
    if np.any(np.isnan(target)):
      return None
    matches = np.isclose(popMatrix, target[np.newaxis, :], rtol=1e-9, atol=1e-12)
    hit = np.where(np.all(matches, axis=1))[0]
    return int(hit[0]) if hit.size else None

  def _inferBestIndexFromObjective(self):
    """
      Fallback helper used when the stored best-point keys no longer match the
      survivor population. Selects the chromosome with the minimal objective
      value from the current mating population.
    """
    if self.popMinObjVals is None:
      return None
    try:
      objValues = np.asarray(self.popMinObjVals, dtype=float)
    except Exception:
      return None
    if objValues.ndim == 1 and objValues.size:
      return int(np.argmin(objValues))
    if objValues.ndim > 1 and objValues.size:
      return int(np.argmin(objValues[0]))
    return None

  def _addToSolutionExport(self, traj, rlz, acceptable):
    """
      Contributes additional entries to the solution export.
      @ In, traj, int, trajectory which should be written
      @ In, rlz, dict, collected point
      @ In, acceptable, bool, acceptability of opt point
      @ Out, toAdd, dict, additional entries
    """
    # meta variables
    ageVal = rlz.get('age', None)
    if ageVal is None:
      if self.popAges is not None and len(np.atleast_1d(self.popAges)) > 0:
        ageVal = np.atleast_1d(self.popAges)[0]
      else:
        ageVal = 0
    toAdd = {'age': ageVal,
             'batchId': self.batchId,
             'AHDp': self.ahdp,
             'AHD': self.ahd,
             'HDSM': self.hdsm
             }

    for var, val in self.constants.items():
      toAdd[var] = val

    toAdd = dict((key, np.atleast_1d(val)) for key, val in toAdd.items())
    for key, val in self._convergenceInfo[traj].items():
      toAdd[f'conv_{key}'] = bool(val)

    return toAdd

  def _formatSolutionExportVariableNames(self, acceptable):
    """
      Does magic formatting for variables, based on this class's needs.
      Extend in inheritors as needed.
      @ In, acceptable, set, set of acceptable entries for solution export for this entity
      @ Out, new, set, modified set of acceptable variables with all formatting complete
    """
    # remaking the list is easier than using the existing one

    acceptable = super(RavenSampled, self)._formatSolutionExportVariableNames(acceptable)
    new = []
    while acceptable:
      template = acceptable.pop()
      if '{CONV}' in template:
        new.extend([template.format(CONV=conv) for conv in self._convergenceCriteria])
      elif '{VAR}' in template:
        new.extend([template.format(VAR=var) for var in self.toBeSampled])
      elif '{OBJ}' in template:
        new.extend([template.format(OBJ=obj) for obj in self._objectiveVar])
      elif '{CONSTRAINT}' in template:
        new.extend([template.format(CONSTRAINT=constraint.name) for constraint in self._constraintFunctions + self._impConstraintFunctions])
      else:
        new.append(template)

    return set(new)
