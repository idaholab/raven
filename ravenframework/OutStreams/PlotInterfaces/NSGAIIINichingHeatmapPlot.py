# Copyright 2017 Battelle Energy Alliance, LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Heatmap of NSGA-III niche occupancy over generations."""

import matplotlib.pyplot as plt
import numpy as np

from .PlotInterface import PlotInterface
from .NSGAIIIPlotUtils import (addOperatorTypeNodes, associatePoints, defaultOperatorTypes, firstFrontRows,
                               generateReferenceDirections, minimizationSpace, readOperatorTypes,
                               replayNormalization, uniqueGenerationRows)
from ...utils import InputData, InputTypes


class NSGAIIINichingHeatmapPlot(PlotInterface):
  """Tracks how many samples map to each reference direction throughout an NSGA-III run."""

  @classmethod
  def getInputSpecification(cls):
    """
      Define the acceptable input for this plot.
      @ In, cls, class, the class for which we are retrieving the specification
      @ Out, spec, InputData.ParameterInput, input specification
    """
    spec = super().getInputSpecification()
    spec.addSub(InputData.parameterInputFactory('source', contentType=InputTypes.StringType,
        descr=r"""SolutionExport DataObject produced by NSGA-III."""))
    spec.addSub(InputData.parameterInputFactory('objectives', contentType=InputTypes.StringListType,
        descr=r"""Objectives handled by the optimizer (>= 3 recommended)."""))
    spec.addSub(InputData.parameterInputFactory('index', contentType=InputTypes.StringType,
        descr=r"""Generation identifier (e.g., batchId)."""))
    spec.addSub(InputData.parameterInputFactory('rank', contentType=InputTypes.IntegerType,
        descr=r"""Optional rank filter before computing niche occupancy."""))
    spec.addSub(InputData.parameterInputFactory('maximize', contentType=InputTypes.StringListType,
        descr=r"""Objectives the optimization maximized (those with \xmlString{max} in the optimizer's
        \xmlNode{type}). They are negated before normalization, as the optimizer does, so the plot shows
        the same niches the optimizer used. Defaults to none (every objective minimized)."""))
    spec.addSub(InputData.parameterInputFactory('populationSize', contentType=InputTypes.IntegerType,
        descr=r"""Override for the NSGA-III population size used to build reference directions."""))
    spec.addSub(InputData.parameterInputFactory('maxGenerations', contentType=InputTypes.IntegerType,
        descr=r"""Optional limit on the number of generations to plot (most recent are kept)."""))
    spec.addSub(InputData.parameterInputFactory('normalizeRows', contentType=InputTypes.StringType,
        descr=r"""Set to 'true' to convert counts into per-generation fractions."""))
    addOperatorTypeNodes(spec, 'NSGAIIINichingHeatmapPlot')
    return spec

  def __init__(self):
    """
      Constructor.
      @ In, None
      @ Out, None
    """
    super().__init__()
    self.printTag = 'NSGA-III Niching Heatmap'
    self.source = None
    self.sourceName = None
    self.objectives = []
    self.maximize = []                # objectives the run maximized; negated before normalization
    self.index = None
    self.rank = None
    self.population = None
    self.maxGenerations = None
    self.normalizeRows = False
    self.operatorTypes = defaultOperatorTypes()   # the run's <referenceDirections>/<objectiveNormalization>/<association> types

  def handleInput(self, spec):
    """
      Read the plot's input specification.
      @ In, spec, InputData.ParameterInput, the parsed input for this plot
      @ Out, None
    """
    super().handleInput(spec)
    source = spec.findFirst('source')
    if source is None:
      self.raiseAnError(IOError, f'Missing <source> for {self.name}.')
    self.sourceName = source.value
    objectives = spec.findFirst('objectives')
    if objectives is None or not objectives.value:
      self.raiseAnError(IOError, f'{self.name} requires <objectives>.')
    self.objectives = objectives.value
    maximize = spec.findFirst('maximize')
    if maximize is not None:
      self.maximize = list(maximize.value)
      unknown = [name for name in self.maximize if name not in self.objectives]
      if unknown:
        self.raiseAnError(IOError, f'<maximize> names {unknown}, which are not in <objectives> for {self.name}.')
    index = spec.findFirst('index')
    if index is None:
      self.raiseAnError(IOError, f'Missing <index> node for {self.name}.')
    self.index = index.value
    rank = spec.findFirst('rank')
    if rank is not None:
      self.rank = int(rank.value)
    populationSize = spec.findFirst('populationSize')
    if populationSize is not None:
      self.population = max(1, int(populationSize.value))
    maxGenerations = spec.findFirst('maxGenerations')
    if maxGenerations is not None and maxGenerations.value:
      self.maxGenerations = max(1, int(maxGenerations.value))
    normalizeRows = spec.findFirst('normalizeRows')
    if normalizeRows is not None and isinstance(normalizeRows.value, str):
      self.normalizeRows = normalizeRows.value.strip().lower() in {'true', '1', 'yes'}
    self.operatorTypes = readOperatorTypes(spec)

  def initialize(self, stepEntities):
    """
      Resolve the source DataObject and validate the requested variables are present.
      @ In, stepEntities, dict, entities available to this OutStream step
      @ Out, None
    """
    super().initialize(stepEntities)
    self.source = self.findSource(self.sourceName, stepEntities)
    if self.source is None:
      self.raiseAnError(IOError, f'No source named "{self.sourceName}" for {self.name}.')
    availableVars = self.source.getVars()
    missing = [var for var in self.objectives + [self.index] if var not in availableVars]
    if missing:
      self.raiseAnError(IOError, f'Source DataObject "{self.source.name}" is missing variables {missing} required by {self.name}.')

  def run(self):
    """
      Build the niche-occupancy heatmap: for each generation, associate the (normalized) samples with
      the NSGA-III reference directions and count how many map to each, then render the counts (or
      per-generation fractions) as a generations-by-directions heatmap with an active-directions trace.
      @ In, None
      @ Out, None
    """
    df = self.source.asDataset().to_dataframe()
    if df.empty:
      self.raiseAWarning(f'{self.name} received an empty data set.')
      return
    if self.index not in df.columns:
      self.raiseAnError(IOError, f'Index column "{self.index}" not present for {self.name}.')
    generations = sorted(df[self.index].unique())
    plotted = set(generations[-self.maxGenerations:] if self.maxGenerations is not None else generations)

    population = self.population or int(uniqueGenerationRows(df[df[self.index] == generations[-1]],
                                                              list(self.objectives)).shape[0])
    population = max(population, 1)
    types = self.operatorTypes
    referenceDirs = generateReferenceDirections(len(self.objectives), population, types['referenceDirections'])

    # normalize every generation in run order so the hyperplane memory carries forward as in the
    # optimizer, even for generations left out of the plot by <maxGenerations>
    subsets = []
    for generation in generations:
      # the last generation is exported twice ("accepted" and "final"): count each individual once
      subset = uniqueGenerationRows(df[df[self.index] == generation], list(self.objectives))
      if not subset.empty:
        subsets.append((generation, subset))
    normalized = replayNormalization([(minimizationSpace(subset[self.objectives].to_numpy(dtype=float),
                                                         self.objectives, self.maximize), firstFrontRows(subset))
                                      for _, subset in subsets], types['objectiveNormalization'])

    occupancy = []
    labels = []
    for (generation, subset), points in zip(subsets, normalized):
      if generation not in plotted:
        continue
      assoc, _ = associatePoints(points, referenceDirs, types['association'])
      if self.rank is not None and 'rank' in subset.columns:
        assoc = assoc[subset['rank'].to_numpy() == self.rank]
        if assoc.size == 0:
          continue
      occupancy.append(np.bincount(assoc, minlength=referenceDirs.shape[0]))
      labels.append(generation)

    if not occupancy:
      self.raiseAWarning(f'{self.name} found no generations with usable samples.')
      return

    matrix = np.vstack(occupancy)
    if self.normalizeRows:
      rowSums = matrix.sum(axis=1, keepdims=True)
      rowSums[rowSums == 0.0] = 1.0
      matrixToPlot = matrix / rowSums
      cbarLabel = 'Fraction of population'
    else:
      matrixToPlot = matrix
      cbarLabel = '# samples'

    # heatmap (generations x directions) and, beside it on the same generation axis, the number of
    # active directions per generation; a twinx() trace would share the direction axis instead
    fig, (ax, axCoverage) = plt.subplots(1, 2, sharey=True, figsize=(12, 5),
                                         gridspec_kw={'width_ratios': [5, 1], 'wspace': 0.05})
    im = ax.imshow(matrixToPlot, aspect='auto', cmap='viridis', origin='lower')
    ax.set_ylabel(self.index)
    ax.set_xlabel('Reference direction index')
    ax.set_yticks(np.arange(len(labels)))
    ax.set_yticklabels(labels)
    if matrix.shape[1] <= 15:
      ax.set_xticks(np.arange(matrix.shape[1]))
    else:
      ax.set_xticks(np.unique(np.linspace(0, matrix.shape[1] - 1, 6).round().astype(int)))

    coverage = np.count_nonzero(matrix > 0, axis=1)
    axCoverage.plot(coverage, np.arange(len(labels)), color='tab:red', linewidth=1.2, marker='o', markersize=4)
    axCoverage.set_xlim(0, referenceDirs.shape[0])
    axCoverage.set_xlabel(f'Active directions\n(of {referenceDirs.shape[0]})')
    axCoverage.grid(True, alpha=0.3)
    cbar = fig.colorbar(im, ax=[ax, axCoverage], fraction=0.046, pad=0.02)
    cbar.set_label(cbarLabel)

    filename = self._createFilename(defaultName=f'{self.name}.png')
    fig.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close(fig)
