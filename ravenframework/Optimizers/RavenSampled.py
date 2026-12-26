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
  Base class for Optimizers using RAVEN's internal sampling mechanics.

  Created 2020-01
  @author: talbpaul
"""
# for future compatibility with Python 3------------------------------------------------------------
from __future__ import division, print_function, unicode_literals, absolute_import
# End compatibility block for Python 3--------------------------------------------------------------

# External Modules----------------------------------------------------------------------------------
import abc
from collections import deque, OrderedDict
import copy
import numpy as np
import xarray as xr
# External Modules End------------------------------------------------------------------------------

# Internal Modules----------------------------------------------------------------------------------
from ..utils import InputData, InputTypes
from .Optimizer import Optimizer
# Internal Modules End------------------------------------------------------------------------------

# Cap on the number of evaluated-point entries kept for deduplication. Without a cap, in-memory
# usage grows with total run length (every evaluated point is kept forever). Oldest entries are
# evicted first; an evicted point is simply no longer recognized as a duplicate and gets
# re-evaluated, which is correct (if wasteful) rather than the alternative of matching it as a
# duplicate but having no cached result to replay.
_MAX_DEDUP_CACHE_SIZE = 5000

class RavenSampled(Optimizer):
  """
    Base class for Optimizers using RAVEN's internal sampling mechanics.
    Handles the following:
     - Maintain queue for required realizations
     - Label and retrieve realizations given labels
     - Manage sign flipping for maximization problems
     - Establish API for convergence checking
     - Establish API to extend labels for particular implementations
     - Implements constraint checking
     - Implements model evaluation limitations
     - Implements rejection strategy (?)
     - Implements convergence persistence
     - Establish API for iterative sample output to solution export
     - Implements specific sampling methods from Sampler (when not present in Optimizer)
  """
  # * * * * * * * * * * * * * * * *
  # Convergence Checks
  # Note these names need to be formatted according to checkConvergence check!
  convFormat = ' ... {name:^12s}: {conv:5s}, {got:1.2e} / {req:1.2e}'

  ##########################
  # Initialization Methods #
  ##########################
  @classmethod
  def getInputSpecification(cls):
    """
      Method to get a reference to a class that specifies the input data for class cls.
      @ In, cls, the class for which we are retrieving the specification
      @ Out, inputSpecification, InputData.ParameterInput, class to use for specifying input of cls.
    """
    specs = super(RavenSampled, cls).getInputSpecification()
    specs.description = 'Base class for Optimizers whose iterative sampling is performed through RAVEN.'
    # initialization: add sampling-based options
    init = specs.getSub('samplerInit')
    limit = InputData.parameterInputFactory('limit', contentType=InputTypes.IntegerType,
        printPriority=100,
        descr=r"""limits the number of Model evaluations that may be performed as part of this optimization.
              For example, a limit of 100 means at most 100 total Model evaluations may be performed.""")
    whenSolnExpEnum = InputTypes.makeEnumType('whenWriteEnum', 'whenWriteType', ['final', 'every'])
    write = InputData.parameterInputFactory('writeSteps', contentType=whenSolnExpEnum,
        printPriority=100,
        descr=r"""delineates when the \xmlNode{SolutionExport} DataObject should be written to. In case
              of \xmlString{final}, only the final optimal solution for each trajectory will be written.
              In case of \xmlString{every}, the \xmlNode{SolutionExport} will be updated with each iteration
              of the Optimizer.""")
    init.addSub(limit)
    init.addSub(write)

    checkpoint = InputData.parameterInputFactory('checkpoint', printPriority=105,
        descr=r"""records the step that runs this optimizer in a checkpoint file while it runs, so that
              an interrupted run can be resumed. A resumed run gives the same results as a run that
              was never interrupted: on resume, RAVEN runs the optimizer again over the recorded
              history, serving every recorded model evaluation from the file instead of running the
              model, checks that every regenerated model input equals the recorded one, and then
              continues the run. See the user guide section on checkpoints.""")
    checkpoint.addSub(InputData.parameterInputFactory('file', contentType=InputTypes.StringType,
        descr=r"""checkpoint file path, relative to the \xmlNode{WorkingDir}.
              \default{\texttt{<stepName>.<optimizerName>.ravenckpt}}"""))
    resumeEnum = InputTypes.makeEnumType('checkpointResume', 'checkpointResumeType', ['no', 'auto', 'yes'])
    checkpoint.addSub(InputData.parameterInputFactory('resume', contentType=resumeEnum,
        descr=r"""whether to resume from the checkpoint file. \xmlString{no}: start a new run and record
              it (an existing file is kept as \texttt{<file>.prev}); \xmlString{auto}: resume if the file
              exists, otherwise start a new run (for batch-queue jobs that resubmit the same input after
              an interruption); \xmlString{yes}: resume, and the file must exist. \default{no}"""))
    specs.addSub(checkpoint)

    return specs

  @classmethod
  def getSolutionExportVariableNames(cls):
    """
      Compiles a list of acceptable SolutionExport variable options.
      @ In, None
      @ Out, ok, list(str), list of acceptable variable names
    """
    ok = super(RavenSampled, cls).getSolutionExportVariableNames()
    ok.update({'trajID': 'integer identifier for different optimization starting locations and paths',
               'iteration': 'integer identifying which iteration (or step, or generation) a trajectory is on',
               'accepted': 'string acceptance status of the potential optimal point (algorithm dependent)',
               'rejectReason':'description of reject reason, \'noImprovement\' means rejected the new optimization point for no improvement from last point, \'implicitConstraintsViolation\' means rejected by implicit constraints violation, return None if the point is accepted',
               '{VAR}': r'any variable from the \xmlNode{TargetEvaluation} input or output; gives the value of that variable at the optimal candidate for this iteration.',
               'modelRuns': 'integer identifying the number of times the model is evaluated up to the current step'
              })

    return ok

  def __init__(self):
    """
      Constructor.
      @ In, None
      @ Out, None
    """
    Optimizer.__init__(self)
    # Instance Variable Initialization
    # public
    self.limit = None  # max samples
    self.type = 'Sampled Optimizer'  # type
    self.batch = 1  # batch size: 1 means no batching (default)
    self.batchId = 0  # Id of each batch of evaluations
    # _protected
    self._writeSteps = 'final'  # when steps should be written
    self._submissionQueue = deque()  # TODO change to Queue.Queue if multithreading samples
    self._stepTracker = {}  # action tracking: what is collected, what needs collecting?
    self._optPointHistory = {}  # a dictionary of deque's by traj (-1 is most recent)
    self._maxHistLen = 2  # FIXME who should set this?
    self._rerunsSinceAccept = {} # by traj, how long since our last accepted point
    # Bounded (see _MAX_DEDUP_CACHE_SIZE) LRU-style cache: key -> saved result for each evaluated
    # point. Also serves as the "already evaluated" lookup for duplicate detection, so a key and
    # its cached result are always evicted together (an evicted point is just no longer flagged
    # as a duplicate, never flagged-but-uncachable).
    self._evaluatedSubmissionData = OrderedDict()
    self._deduplicatedSubmissions = []  # Duplicate runs we skipped now and will be restored later from cached results.
    # __private
    self.__stepCounter = {}  # tracks the "generation" or "iteration" of each trajectory -> iteration is defined by inheritor
    # additional methods
    # # register adaptive sample identification criteria
    self.registerIdentifier('step')  # the step within the action
    self._finals = []                # A list of unique final points
    #These objective multipliers are used so that the objective can always
    # appear as a minimization problem internally.
    # This multipiles by -1 to turn a maximization problem to a minimization
    # problem.
    self._objMult = {} #max will be -1, min will be 1
    self._objMultArray = np.array([])
    # checkpoint (the step that runs this optimizer records and replays it, see Steps/MultiRun.py)
    self._checkpointFile = None    # checkpoint file path relative to the WorkingDir, None for the default name
    self._checkpointResume = None  # None if no <checkpoint> node, else 'no', 'auto' or 'yes'
    self._inputXmlText = ''        # this optimizer's input node as text, kept for checkpoint messages

  def _readMoreXML(self, xmlNode):
    """
      Reads the input node, keeping it as text so that a checkpoint can show what changed in the input.
      @ In, xmlNode, xml.etree.ElementTree.Element, this optimizer's input node
      @ Out, None
    """
    # (without the <checkpoint> node itself, which changes between recording and resuming)
    self._inputXmlText = self._nodeText(xmlNode, skip=('checkpoint',))
    Optimizer._readMoreXML(self, xmlNode)

  @classmethod
  def _nodeText(cls, node, indent='', skip=()):
    """
      Renders an input node and its children as indented text (one element per line).
      @ In, node, xml.etree.ElementTree.Element, node
      @ In, indent, str, optional, indentation of this node
      @ In, skip, tuple(str), optional, tags of child nodes to leave out
      @ Out, text, str, rendered node
    """
    attrib = ''.join(f' {key}="{val}"' for key, val in node.attrib.items())
    text = (node.text or '').strip()
    children = [child for child in node if child.tag not in skip]
    if not children:
      return f'{indent}<{node.tag}{attrib}>{text}</{node.tag}>'
    lines = [f'{indent}<{node.tag}{attrib}>{text}']
    lines.extend(cls._nodeText(child, indent + '  ') for child in children)
    lines.append(f'{indent}</{node.tag}>')
    return '\n'.join(lines)

  def handleInput(self, paramInput):
    """
      Read input specs
      @ In, paramInput, InputData.ParameterInput, parameter specs interpreted
      @ Out, None
    """
    Optimizer.handleInput(self, paramInput)
    # samplerInit
    init = paramInput.findFirst('samplerInit')
    if init is not None:
      # limit
      limit = init.findFirst('limit')
      if limit is not None:
        self.limit = limit.value
      # writeSteps
      writeSteps = init.findFirst('writeSteps')
      if writeSteps is not None:
        self._writeSteps = writeSteps.value
    # checkpoint
    checkpoint = paramInput.findFirst('checkpoint')
    if checkpoint is not None:
      self._checkpointResume = 'no'
      fileNode = checkpoint.findFirst('file')
      if fileNode is not None:
        self._checkpointFile = fileNode.value.strip()
      resumeNode = checkpoint.findFirst('resume')
      if resumeNode is not None:
        self._checkpointResume = resumeNode.value
    # additional checks
    if self.limit is None:
      self.raiseAnError(IOError, 'A <limit> is required for any RavenSampled Optimizer!')
    self._objMultArray = np.ones(len(self._objectiveVar))
    for i in range(len(self._objectiveVar)):
      if self._minMax[i] == 'max':
        self._objMult[self._objectiveVar[i]] = -1
        self._objMultArray[i] = -1
      else:
        self._objMult[self._objectiveVar[i]] = 1


  def initialize(self, externalSeeding=None, solutionExport=None):
    """
      This function should be called every time a clean optimizer is needed. Called before takeAstep in <Step>
      @ In, externalSeeding, int, optional, external seed
      @ In, solutionExport, DataObject, optional, a PointSet to hold the solution
      @ Out, None
    """
    Optimizer.initialize(self, externalSeeding=externalSeeding, solutionExport=solutionExport)
    self.batch = 1
    self.batchId = 0

  ###############
  # Run Methods #
  ###############
  @abc.abstractmethod
  def _useRealization(self, info, rlz):
    """
      Used to feedback the collected runs into actionable items within the sampler.
      @ In, info, dict, identifying information about the realization
      @ In, rlz, dict, realized realization (corrected for min-max)
      @ Out, None
    """

  @abc.abstractmethod
  def checkConvergence(self, traj, new, old):
    """
      Check for trajectory convergence
      @ In, traj, int, trajectory identifier
      @ In, new, dict, new opt point
      @ In, old, dict, previous opt point
    """

  @abc.abstractmethod
  def _checkForImprovement(self, new, old):
    """
      Determine if the new value is sufficient improved over the old.
      @ In, new, float, new optimization value
      @ In, old, float, previous optimization value
      @ Out, improved, bool, True if "sufficiently" improved or False if not.
    """

  def _initializeStep(self, traj):
    """
      Initializes a new step in the optimization process.
      @ In, traj, int, the trajectory of interest
      @ Out, None
    """
    self._stepTracker[traj] = {'opt': None}  # add entries in inheritors as needed

  def amIreadyToProvideAnInput(self):
    """
      This is a method that should be called from any user of the optimizer before requiring the generation of a new input.
      This method act as a "traffic light" for generating a new input.
      Reason for not being ready could be for example: exceeding number of model evaluation, convergence criteria met, etc.
      @ In, None
      @ Out, ready, bool, indicating the readiness of the optimizer to generate a new input.
    """
    # if any trajectories are still active, we're ready to provide an input
    ready = Optimizer.amIreadyToProvideAnInput(self)

    # This guard is checked in amIreadyToProvideAnInput, before localFinalizeActualSampling is called.
    # If all realizations are deduplicated, localFinalizeActualSampling (and therefore _useRealization)
    # is not called, so _submissionQueue remains empty. In that case, MultiRun would stop early
    # (see line 247 of MultiRun.py), so we replay deduplicated realizations through _useRealization.
    if ready and len(self._submissionQueue) == 0 and self._deduplicatedSubmissions and len(self._prefixToIdentifiers) == 0:
      self.raiseADebug('No queued runs remain; restoring deduplicated submissions from cache.')
      restoredInfo, restoredRlz = self._restoreDeduplicatedSubmissions()
      if restoredRlz is not None:
        self._useRealization(restoredInfo, restoredRlz)

    # we're not ready yet if we don't have anything in queue
    ready = ready and len(self._submissionQueue) != 0
    return ready

  def localGenerateInput(self, model, inp):
    """
      Provides the next sample to take.
      After this method is called, the self.inputInfo should be ready to be sent
      to the model
      @ In, model, model instance, an instance of a model
      @ In, inp, list, a list of the original needed inputs for the model (e.g. list of files, etc.)
      @ Out, None
    """
    runsToGenerate = min(self.batch, len(self._submissionQueue))
    if self.batch > 1:
      self.inputInfo['batchMode'] = True
      batchData = []
      self.batchId += 1
    else:
      self.inputInfo['batchMode'] = False
    for _ in range(runsToGenerate):
      inputInfo = {'SampledVarsPb':{}, 'batchMode':self.inputInfo['batchMode']}  # ,'prefix': str(self.batchId)+'_'+str(i)
      if self.counter == self.limit + 1:
        break
      # get point from stack
      point, info = self._submissionQueue.popleft()
      point = self.denormalizeData(point)
      # assign a tracking prefix
      # prefix = inputInfo['prefix']
      prefix = self.inputInfo['prefix']
      inputInfo['prefix'] = prefix
      # register the point tracking information
      self._registerSample(prefix, info)
      # build the point in the way the Sampler expects
      for var in self.toBeSampled:  # , val in point.items():
        val = point[var] if isinstance(point[var], float) else np.atleast_1d(point[var].data)[0]
        self.values[var] = val  # TODO should be np.atleast_1d?
        ptProb = self.distDict[var].pdf(val)
        # sampler-required meta information # TODO should we not require this?
        inputInfo[f'ProbabilityWeight-{var}'] = ptProb
        inputInfo['SampledVarsPb'][var] = ptProb
      inputInfo['ProbabilityWeight'] = 1  # TODO assume all weight 1? Not well-distributed samples
      inputInfo['PointProbability'] = np.prod([x for x in inputInfo['SampledVarsPb'].values()])
      inputInfo['SamplerType'] = self.type
      if self.inputInfo['batchMode']:
        inputInfo['SampledVars'] = self.values
        inputInfo['batchId'] = self.batchId
        batchData.append(copy.deepcopy(inputInfo))
      else:
        inputInfo['SampledVars'] = self.values
        inputInfo['batchId'] = self.batchId
        self.inputInfo.update(inputInfo)
    if self.batch > 1:
      self.inputInfo['batchInfo'] = {'nRuns': len(batchData), 'batchRealizations': batchData, 'batchId': str('gen_' + str(self.batchId))}

  # @profile
  def localFinalizeActualSampling(self, jobObject, model, myInput):
    """
      Runs after each sample is collected from the JobHandler.
      @ In, jobObject, Runner instance, job runner entity
      @ In, model, Model instance, RAVEN model that was run
      @ In, myInput, list, generated inputs for run
      @ Out, None
    """
    Optimizer.localFinalizeActualSampling(self, jobObject, model, myInput)
    # TODO should this be an Optimizer class action instead of Sampled?
    # collect finished job
    prefix = jobObject.getMetadata()['prefix']
    # If we're not looking for the prefix, don't bother with using it
    # this usually happens if we've cancelled the run but it's already done
    if not self.stillLookingForPrefix(prefix):
      return
    # FIXME implicit constraints probable should be handled here too
    # get information and realization, and update trajectories
    info = self.getIdentifierFromPrefix(prefix, pop=True)
    if self.batch == 1:
      _, rlz = self._targetEvaluation.realization(matchDict={'prefix': prefix}, asDataSet=False)
    else:
      # NOTE if here, then rlz is actually a xr.Dataset, NOT a dictionary!!
      _, rlz = self._targetEvaluation.realization(matchDict={'batchId': self.batchId}, asDataSet=True, first=False)
    # _, full = self._targetEvaluation.realization(matchDict={'prefix': prefix}, asDataSet=False)
    if self._targetEvaluation.isEmpty:
      self.raiseAnError(RuntimeError, f'Expected to find entry with prefix "{prefix}" in TargetEvaluation "{self._targetEvaluation.name}", but it is empty!')
    _, full = self._targetEvaluation.realization(matchDict={'prefix': prefix})
    if full is None:
      self.raiseAnError(RuntimeError, f'Expected to find entry with prefix "{prefix}" in TargetEvaluation! Found: {self._targetEvaluation.getVarValues("prefix")}')
    # trim down opt point to the useful parts
    # TODO making a new dict might be costly, maybe worth just passing whole point?
    # # testing suggests no big deal on smaller problem
    # the sign of the objective function is flipped in case we do maximization
    # so get the correct-signed value into the realization

    for objVar in self._objectiveVar:
      rlz[objVar] *= self._objMult[objVar]
    # TODO FIXME let normalizeData work on an xr.DataSet (batch) not just a dictionary!
    # NOTE:
    # Previously we called _useRealization(info, rlz) directly here.
    # With dedup enabled, skipped duplicates never produce a fresh model result, so we must:
    #  1) normalize and cache the current realization by submission key,
    #  2) restore any pending deduplicated submissions from cache,
    #  3) forward one merged/restored payload to _useRealization.
    # This keeps optimizer state transitions identical for both evaluated and deduplicated points.
    rlz = self.normalizeData(rlz)
    self._cacheEvaluatedSubmissionPoints(rlz)
    restoredInfo, restoredRlz = self._restoreDeduplicatedSubmissions(info, rlz)
    if restoredRlz is not None:
      self._useRealization(restoredInfo, restoredRlz)

  def getCheckpointSettings(self):
    """
      Provides the checkpoint settings from the input to the step that records and replays this optimizer.
      @ In, None
      @ Out, settings, dict or None, {'file': str or None, 'resume': 'no', 'auto' or 'yes'},
        or None if no checkpoint was requested
    """
    if self._checkpointResume is None:
      return None
    return {'file': self._checkpointFile, 'resume': self._checkpointResume}

  def getCheckpointIdentity(self):
    """
      Provides the settings a checkpoint must agree with before it is replayed (a quick structural check;
      the replay itself decides whether the recorded history is valid under the current input).
      @ In, None
      @ Out, identity, dict, JSON-serializable description of this optimizer
    """
    return {'class': self.__class__.__name__,
            'name': self.name,
            'variables': sorted(self.toBeSampled.keys()),
            'objectives': list(self._objectiveVar),
            'minMax': list(self._minMax)}

  def getCheckpointInputText(self):
    """
      Provides this optimizer's input node as text, for checkpoint headers and divergence messages.
      @ In, None
      @ Out, text, str, input node
    """
    return self._inputXmlText

  def finalizeSampler(self, failedRuns):
    """
      Last tasks to perform before Step is finished.
      @ In, failedRuns, list, runs that failed as part of this sampling
      @ Out, None
    """
    # get and print the best trajectory obtained
    bestValue = None
    bestTraj = None
    bestPoint = None


    # check converged trajectories
    self.raiseAMessage('*' * 80)
    self.raiseAMessage('Optimizer Final Results:')
    self.raiseADebug('')
    self.raiseADebug(' - Trajectory Results:')
    self.raiseADebug('  TRAJ   STATUS    VALUE')
    statusTemplate = '   {traj:2d}  {status:^11s}  {val}'
    templateNoValue = '   {traj:2d}  {status:^11s}'
    # Define the template for the values
    valueTemplate = '{val}'

    # print cancelled traj
    for traj, info in self._cancelledTraj.items():
      val = info['value']
      status = info['reason']
      self.raiseADebug(statusTemplate.format(status=status, traj=traj, val=self._objMultArray * val))
    # check converged traj
    for traj, info in self._convergedTraj.items():
      opt = self._optPointHistory[traj][-1][0]
      val = info['value']

      # Format the values in the array
      formattedValues = np.vectorize(lambda v: valueTemplate.format(val=v))(self._objMultArray*val)

      # Combine the formatted values into a single string with appropriate spacing
      formattedValuesString = '\n'.join(['   '.join(row) for row in formattedValues])

      # Raise debug message for the entire formatted string
      self.raiseADebug(templateNoValue.format(status='converged', traj=traj)+formattedValuesString.format(formattedValues))
      if bestValue is None or val < bestValue:
        bestTraj = traj
        bestValue = val

    if bestValue is not None:
      traj = bestTraj
    else:
      # further check active unfinished trajectories
      # FIXME why should there be any active, unfinished trajectories when we're cleaning up sampler?
      # FIXME why only 0?? what if it's other trajectories that are active and unfinished?
      self.raiseAWarning("No bestValue found in the trajectories, "+
                         "this may indicate problems finding a solution. "+
                         "Arbitarily defaulting to using trajectory 0.")
      traj = 0
      bestTraj = traj
    # sanity check: if there's no history (we never got any answers) then report rather than crash
    if len(self._optPointHistory[traj]) == 0:
      self.raiseAnError(RuntimeError, f'There is no optimization history for traj {traj}! ' +
                        'Perhaps the Model failed?')

    ## If any solution in the history has a higher objective value than what is found in ._optPointHistory, add it to opt. NOTE: this only searches the most recent iteration of the optimizer.
    opt = self._optPointHistory[traj][-1][0]

    self._solutionExport.asDataset() #empty _collector into _data
    ## Search the rest of the population (GA-only: _sampledPopulationInfo is set in
    ## GeneticAlgorithm.__init__ and filled by GeneticAlgorithm._recordSampledPopulation for single-objective
    ## runs only (multi-objective GAs leave it empty, see MultiObjectiveGeneticAlgorithm._useRealization); other RavenSampled
    ## optimizers never define this attribute, so hasattr() correctly skips them here.
    ## NOTE: this was previously misnamed "_sampledHistoryInfo" during a 2026-09-01
    ## generalization pass, which silently disabled this block for every optimizer, GA included.
    if hasattr(self,"_sampledPopulationInfo"):
      bestInPopulation = {}
      # find best solns from the population
      for soln1 in self._sampledPopulationInfo:
          if not bestInPopulation:
              bestInPopulation[soln1] = self._sampledPopulationInfo[soln1]
          else:
              for soln2 in copy.deepcopy(bestInPopulation):
                  if (self._sampledPopulationInfo[soln1] > bestInPopulation[soln2]).all():
                      del bestInPopulation[soln2] #replace previous entry with better one
                      bestInPopulation[soln1] = self._sampledPopulationInfo[soln1]
                  elif (self._sampledPopulationInfo[soln1] > bestInPopulation[soln2]).any():
                      bestInPopulation[soln1] = self._sampledPopulationInfo[soln1]
      # try to add best solns to list of optimal solns. _sampledPopulationInfo holds FITNESS values (larger is
      # better), so compare them with the incumbent's fitness, not with its objective: the two are on different
      # scales, and comparing them added worse (even infeasible) points as extra "final" optima.
      incumbentFitness = opt.get('fitness')
      for soln in bestInPopulation:
        if incumbentFitness is None:
          break
        if (bestInPopulation[soln] > max(np.atleast_1d(incumbentFitness))).any():
            for indx in range(len(self._solutionExport._data[list(self._solutionExport._data)[0]])): #search the population data for the inputs in soln
              if np.all(np.array(soln) == [self._solutionExport._data[key][indx].item() for key in self.toBeSampled]):
                # add soln values from population data to opt
                for key in list(opt):
                  try:
                    if key in self._objectiveVar:
                      minMaxC = {'max':-1, 'min':1} #convert objective scales to the expected format in 'opt'
                      opt[key] = np.append(opt[key], self._solutionExport._data[key][indx].item() * minMaxC[self._minMax[self._objectiveVar.index(key)]])
                    else:
                      opt[key] = np.append(opt[key], self._solutionExport._data[key][indx].item())
                  except KeyError:
                    opt[key] = np.append(opt[key], None) #If the key is missing from solutionExport, it isn't in the addRealization and won't be used anyway.
                break # NOTE: it shouldn't be possible, but this would fail silently if soln isn't found in the population data

    #Note: bestTraj == traj
    for i in range(len(np.atleast_1d(opt[self._objectiveVar[0]]))):
      optElm = {key: np.atleast_1d(opt[key])[i] for key in opt}
      bestOpt = self.denormalizeData(optElm)
      bestPoint = dict((var, bestOpt[var]) for var in self.toBeSampled)

      val = np.array([optElm[obj] for obj in self._objectiveVar])
      self.raiseADebug(statusTemplate.format(status='active', traj=traj, val=self._objMultArray * val))
      self.raiseADebug('')
      self.raiseAMessage(' - Final Optimal Point:')
      finalTemplate = '    {name}  {value}'
      self.raiseAMessage(finalTemplate.format(name=self._objectiveVar, value=self._objMultArray * val))
      self.raiseAMessage(finalTemplate.format(name='trajID', value=bestTraj))
      for var, val in bestPoint.items():
        self.raiseAMessage(finalTemplate.format(name=var, value=val))
      self.raiseAMessage('*' * 80)
      # write final best solution to soln export
      if bestPoint not in self._finals:
          self._validateFinalFront(optElm)
          self._updateSolutionExport(bestTraj, self.normalizeData(bestOpt), 'final', 'None')
          self._finals.append(bestPoint)


  def _validateFinalFront(self, candidate):
    """
      Hook to sanity-check a final optimal point before it is exported. No-op by default;
      multi-objective optimizers override it.
      @ In, candidate, dict, the final optimal point (minimization space)
      @ Out, None
    """
    return

  def flush(self):
    """
      Reset Optimizer attributes to allow rerunning a workflow
      @ In, None
      @ Out, None
    """
    super().flush()
    self._stepTracker = {}
    self._optPointHistory = {}
    self._rerunsSinceAccept = {}
    self.__stepCounter = {}
    self._submissionQueue = deque()
    self._evaluatedSubmissionData = OrderedDict()
    self._deduplicatedSubmissions = []

  ###################
  # Utility Methods #
  ###################
  def _makeSubmissionKey(self, point):
    """
      Creates a hashable key from sampled variable values in a point.
      @ In, point, dict, sampled variable values for a single realization
      @ Out, key, tuple, hashable representation of the sampled point
    """
    key = []
    for var in sorted(self.toBeSampled.keys()):
      val = point[var]
      if hasattr(val, 'values'):
        val = val.values
      if hasattr(val, 'data'):
        val = val.data
      arr = np.asarray(val).reshape(-1)
      # key on exact values (not int(x)): truncating would collapse every continuous point
      # sharing an integer part (e.g. all [0,1]-normalized values) onto the same key
      key.append(tuple(float(x) for x in arr))
    return tuple(key)

  def _cacheEvaluatedSubmissionPoints(self, rlz):
    """
      Caches evaluated points so later duplicate submissions can be skipped.
      @ In, rlz, dict or xr.Dataset, normalized realization(s)
      @ Out, None
    """
    if not self._deduplication:
      return
    if isinstance(rlz, dict):
      key = self._makeSubmissionKey(rlz)
      self._evaluatedSubmissionData[key] = copy.deepcopy(rlz)
      self._evaluatedSubmissionData.move_to_end(key)
      self._trimDedupCache()
      return
    if 'RAVEN_sample_ID' not in rlz.sizes:
      return
    for i in range(rlz.sizes['RAVEN_sample_ID']):
      point = {var: np.atleast_1d(rlz[var].data)[i] for var in self.toBeSampled}
      key = self._makeSubmissionKey(point)
      cached = rlz.isel({'RAVEN_sample_ID': [i]}).copy(deep=True)
      self._evaluatedSubmissionData[key] = cached
      self._evaluatedSubmissionData.move_to_end(key)
      self._trimDedupCache()

  def _trimDedupCache(self):
    """
      Evicts the least-recently-added entries from the deduplication cache once it exceeds
      _MAX_DEDUP_CACHE_SIZE, bounding memory use.
      @ In, None
      @ Out, None
    """
    while len(self._evaluatedSubmissionData) > _MAX_DEDUP_CACHE_SIZE:
      self._evaluatedSubmissionData.popitem(last=False)

  def _recordDeduplicatedSubmission(self, key, info):
    """
      Records a duplicate submission for dedup processing in finalize.
      @ In, key, tuple, hashable key for sampled point
      @ In, info, dict, run tracking information
      @ Out, recorded, bool, True if duplicate was recorded
    """
    self.raiseADebug(f'Recording duplicate run for dedup processing: {info}')
    self._deduplicatedSubmissions.append((key, copy.deepcopy(info)))
    return True

  def _overwriteBatchId(self, rlz):
    """
      Overwrite batchId in restored realizations with the current optimizer batch.
      @ In, rlz, dict or xr.Dataset, realization(s) to update
      @ Out, updated, dict or xr.Dataset, realization(s) with updated batchId
    """
    if rlz is None:
      return None
    if isinstance(rlz, dict):
      updated = copy.deepcopy(rlz)
      updated['batchId'] = self.batchId
      return updated
    if isinstance(rlz, xr.Dataset):
      updated = rlz.copy(deep=True)
      sampleDim = None
      if 'RAVEN_sample_ID' in updated.sizes:
        sampleDim = 'RAVEN_sample_ID'
      elif len(updated.sizes) == 1:
        sampleDim = next(iter(updated.sizes))
      if sampleDim is None:
        updated['batchId'] = self.batchId
      else:
        updated['batchId'] = xr.DataArray(np.full(updated.sizes[sampleDim], self.batchId), dims=[sampleDim])
      return updated
    return rlz

  def _restoreDeduplicatedSubmissions(self, info=None, rlz=None):
    """
      Restores deduplicated submissions by combining cached realizations
      with an optional freshly evaluated realization.
      This method only prepares merged/restored realizations; it does not call _useRealization.
      @ In, info, dict, optional, tracking information for rlz
      @ In, rlz, dict or xr.Dataset, optional, freshly evaluated normalized realization
      @ Out, restoredInfo, dict or None, tracking information for restored rlz
      @ Out, restoredRlz, dict or xr.Dataset or None, realization ready for _useRealization
    """
    pendingDedup = self._deduplicatedSubmissions
    self._deduplicatedSubmissions = []
    datasetRestores = []
    dictRestores = []
    for key, dedupInfo in pendingDedup:
      cached = self._evaluatedSubmissionData.get(key)
      if isinstance(cached, xr.Dataset):
        datasetRestores.append((key, copy.deepcopy(dedupInfo), copy.deepcopy(cached)))
      elif isinstance(cached, dict):
        dictRestores.append((key, copy.deepcopy(dedupInfo), copy.deepcopy(cached)))

    if isinstance(rlz, xr.Dataset):
      mergedPieces = [rlz]
      mergedInfo = copy.deepcopy(info)
      if datasetRestores:
        mergedPieces.extend([cached for _, _, cached in datasetRestores])
      if dictRestores:
        self._deduplicatedSubmissions.extend([(key, dedupInfo) for key, dedupInfo, _ in dictRestores])
      return mergedInfo, self._overwriteBatchId(xr.concat(mergedPieces, dim='RAVEN_sample_ID'))

    if rlz is not None:
      if datasetRestores:
        self._deduplicatedSubmissions.extend([(key, dedupInfo) for key, dedupInfo, _ in datasetRestores])
      if dictRestores:
        self._deduplicatedSubmissions.extend([(key, dedupInfo) for key, dedupInfo, _ in dictRestores])
      return copy.deepcopy(info), self._overwriteBatchId(rlz)

    if dictRestores:
      key, dedupInfo, cached = dictRestores[0]
      if len(dictRestores) > 1:
        self._deduplicatedSubmissions.extend([(k, i) for k, i, _ in dictRestores[1:]])
      if datasetRestores:
        self._deduplicatedSubmissions.extend([(k, i) for k, i, _ in datasetRestores])
      return dedupInfo, self._overwriteBatchId(cached)

    if datasetRestores:
      merged = xr.concat([cached for _, _, cached in datasetRestores], dim='RAVEN_sample_ID')
      return datasetRestores[0][1], self._overwriteBatchId(merged)

    return None, None

  def _queueSubmission(self, point, info):
    """
      Adds a run to the submission queue, skipping duplicates when deduplication is active.
      @ In, point, dict, normalized point to submit
      @ In, info, dict, run tracking information
      @ Out, queued, bool, True if point was queued
    """
    if self._deduplication:
      key = self._makeSubmissionKey(point)
      if key in self._evaluatedSubmissionData:
        self.raiseADebug(f'Skipping duplicate run: {self.denormalizeData(point)} | {info}')
        self._recordDeduplicatedSubmission(key, info)
        return False
    self.raiseADebug(f'Adding run to queue: {self.denormalizeData(point)} | {info}')
    self._submissionQueue.append((point, info))
    return True

  def incrementIteration(self, traj):
    """
      Increments the "generation" or "iteration" of an optimization algorithm.
      The definition of generation is algorithm-specific; this is a utility for tracking only.
      @ In, traj, int, identifier for trajectory
      @ Out, None
    """
    self.__stepCounter[traj] += 1

  def getIteration(self, traj):
    """
      Provides the "generation" or "iteration" of an optimization algorithm.
      The definition of generation is algorithm-specific; this is a utility for tracking only.
      @ In, traj, int, identifier for trajectory
      @ Out, counter, int, iteration of the trajectory
    """
    return self.__stepCounter[traj]

  # * * * * * * * * * * * *
  # Constraint Handling
  def _handleExplicitConstraints(self, proposed, previous, pointType):
    """
      Considers all explicit (i.e. input-based) constraints
      @ In, proposed, dict, NORMALIZED sample opt point
      @ In, previous, dict, NORMALIZED previous opt point
      @ In, pointType, string, type of point to handle constraints for
      @ Out, normed, dict, suggested NORMALIZED constraint-handled point
      @ Out, modded, bool, whether point was modified or not
    """
    denormed = self.denormalizeData(proposed)
    # check and fix boundaries
    denormed, boundaryModded = self._applyBoundaryConstraints(denormed)
    normed = self.normalizeData(denormed)
    # fix functionals
    normed, funcModded = self._applyFunctionalConstraints(normed, previous)
    modded = boundaryModded or funcModded

    return normed, modded

  def _checkFunctionalConstraints(self, point):
    """
      Checks that provided point does not violate functional constraints
      @ In, point, dict, suggested point to submit (denormalized)
      @ Out, allOkay, bool, False if violations found else True
    """
    allOkay = True
    inputs = dict(point)
    inputs.update(self.constants)
    for constraint in self._constraintFunctions:
      okay = constraint.evaluate('constrain', inputs)
      if not okay:
        self.raiseADebug(f'Functional constraint "{constraint.name}" was violated!')
        self.raiseADebug(' ... point:', point)
      allOkay *= okay

    return bool(allOkay)

  def _applyBoundaryConstraints(self, point):
    """
      Checks and fixes boundary constraints of variables in "point" -> DENORMED point expected!
      @ In, point, dict, potential point against which to check
      @ Out, point, dict, adjusted variables
      @ Out, modded, bool, whether point was modified or not
    """
    # TODO should some of this go into the parent Optimizer class, such as the boundary acquiring?
    modded = False
    for var in self.toBeSampled:
      dist = self.distDict[var]
      val = point[var]
      lower = dist.lowerBound
      upper = dist.upperBound
      if val < lower:
        self.raiseADebug(f' BOUNDARY VIOLATION "{var}" suggested value: {val:1.3e} lower bound: {lower:1.3e} under by {lower - val:1.3e}')
        self.raiseADebug(f' ... -> for point {point}')
        point[var] = lower
        modded = True
      elif val > upper:
        self.raiseADebug(f' BOUNDARY VIOLATION "{var}" suggested value: {val:1.3e} upper bound: {upper:1.3e} over by {val - upper:1.3e}')
        self.raiseADebug(f' ... -> for point {point}')
        point[var] = upper
        modded = True

    return point, modded

  def _checkBoundaryConstraints(self, point):
    """
      Checks (NOT fixes) boundary constraints of variables in "point" -> DENORMED point expected!
      @ In, point, dict, potential point against which to check
      @ Out, okay, bool, True if no constraints violated
    """
    okay = True
    for var in self.toBeSampled:
      dist = self.distDict[var]
      val = point[var]
      lower = dist.lowerBound
      upper = dist.upperBound
      if val < lower or val > upper:
        okay = False
        break
    return okay

  @abc.abstractmethod
  def _applyFunctionalConstraints(self, suggested, previous):
    """
      fixes functional constraints of variables in "point" -> DENORMED point expected!
      @ In, suggested, dict, potential point to apply constraints to
      @ In, previous, dict, previous opt point in consideration
      @ Out, point, dict, adjusted variables
      @ Out, modded, bool, whether point was modified or not
    """

  def _handleImplicitConstraints(self, previous):
    """
      Considers all implicit constraints
      @ In, previous, dict, NORMALIZED previous opt point
      @ Out, accept, bool, whether point was satisfied implicit constraints
    """
    normed = copy.deepcopy(previous)
    oldVal = normed[self._objectiveVar[0]]
    normed.pop(self._objectiveVar[0], oldVal)
    denormed = self.denormalizeData(normed)
    denormed[self._objectiveVar[0]] = oldVal
    accept = self._checkImpFunctionalConstraints(denormed)

    return accept

  def _checkImpFunctionalConstraints(self, previous):
    """
      Checks that provided point does not violate implicit functional constraints
      @ In, previous, dict, previous opt point (denormalized)
      @ Out, allOkay, bool, False if violations found else True
    """
    allOkay = True
    inputs = dict(previous)
    for impConstraint in self._impConstraintFunctions:
      okay = impConstraint.evaluate('implicitConstraint', inputs)
      if not okay:
        self.raiseADebug(f'Implicit constraint "{impConstraint.name}" was violated!')
        self.raiseADebug(' ... point:', previous)
      allOkay *= okay

    return bool(allOkay)

  # END constraint handling
  # * * * * * * * * * * * *

  # * * * * * * * * * * * * * * * *
  # Resolving potential opt points
  def _resolveNewOptPoint(self, traj, rlz, minObjVal, info):
    """
      Consider and store a new optimal point
      @ In, traj, int, trajectory for this new point
      @ In, info, dict, identifying information about the realization
      @ In, rlz, xr.DataSet, batched realizations
      @ In, minObjVal, list of floats, minimization-space objective values
    """
    self.raiseADebug('*' * 80)
    self.raiseADebug(f'Trajectory {traj} iteration {info["step"]} resolving new opt point ...')
    # note the collection of the opt point
    self._stepTracker[traj]['opt'] = (rlz, info)
    # FIXME check implicit constraints? Function call, - Jia
    acceptable, old, rejectReason = self._checkAcceptability(traj, rlz, minObjVal, info)
    converged = self._updateConvergence(traj, rlz, old, acceptable)
    # we only want to update persistence if we've accepted a new point.
    # We don't want rejected points to count against our convergence.
    if acceptable in ['accepted']:
      self._updatePersistence(traj, converged, minObjVal)
    # NOTE: the solution export needs to be updated BEFORE we run rejectOptPoint or extend the opt
    #       point history.
    if self._writeSteps == 'every':
      self._updateSolutionExport(traj, rlz, acceptable, rejectReason)
    self.raiseADebug('*' * 80)
    # decide what to do next
    if acceptable in ['accepted', 'first']:
      # record history
      self._optPointHistory[traj].append((rlz, info))
      self._rerunsSinceAccept[traj] = 0
      # nothing else to do but wait for the grad points to be collected
    elif acceptable == 'rejected':
      self._rejectOptPoint(traj, info, old)
    elif acceptable == 'rerun':
      # update the most recently obtained minimization-space objective value for the rerun point
      # NOTE we do this because if we got "lucky" in an opt point evaluation, we can get stuck
      #      there even as we rerun and discover that original value is not reliable.
      # so use successive reruns to update the average
      # note 1 rerun means 2 total values to work with, so use this in averaging update
      # TODO could we ever use old rerun gradients to inform the gradient direction as well?
      self._rerunsSinceAccept[traj] += 1
      N = self._rerunsSinceAccept[traj] + 1
      oldMinObjVal = self._optPointHistory[traj][-1][0][self._objectiveVar[0]]
      newAvg = ((N-1)*oldMinObjVal + minObjVal) / N
      self._optPointHistory[traj][-1][0][self._objectiveVar[0]] = newAvg
    else:
      self.raiseAnError(f'Unrecognized acceptability: "{acceptable}"')

  # support methods for _resolveNewOptPoint
  @abc.abstractmethod
  def _checkAcceptability(self, traj, opt, minObjVal):
    """
      Check if new opt point is acceptably better than the old one
      @ In, traj, int, identifier
      @ In, opt, dict, new opt point
      @ In, minObjVal, float, new minimization-space objective value
      @ Out, acceptable, str, acceptability condition for point
      @ Out, old, dict, old opt point
      @ Out, rejectReason, str, reject reason of opt point, or return None if accepted
    """

  @abc.abstractmethod
  def _updateConvergence(self, traj, new, old, acceptable):
    """
      Updates convergence information for trajectory
      @ In, traj, int, identifier
      @ In, new, dict, new point
      @ In, old, dict, old point
      @ In, acceptable, str, condition of new point
    """

  @abc.abstractmethod
  def _updatePersistence(self, traj, converged, minObjVal):
    """
      Update persistence tracking state variables
      @ In, traj, identifier
      @ In, converged, bool, convergence check result
      @ In, minObjVal, float, new minimization-space objective value
      @ Out, None
    """

  @abc.abstractmethod
  def _rejectOptPoint(self, traj, info, old):
    """
      Having rejected the suggested opt point, take actions so we can move forward
      @ In, traj, int, identifier
      @ In, info, dict, meta information about the opt point
      @ In, old, dict, previous optimal point (to resubmit)
    """

  def _updateSolutionExport(self, traj, rlz, acceptable, rejectReason):
    """
      Stores information to the solution export.
      @ In, traj, int, trajectory which should be written
      @ In, rlz, dict, collected point
      @ In, acceptable, bool, acceptability of opt point
      @ In, rejectReason, str, reject reason of opt point, or return None if accepted
      @ Out, None
    """
    # make a holder for the realization that will go to the solutionExport
    toExport = {}
    # add some meta information
    toExport.update({'iteration': self.getIteration(traj),
                     'trajID': traj,
                     'accepted': acceptable,
                     'rejectReason': rejectReason,
                     'modelRuns': self.counter
                    })
    # add the contents of the realization
    toExport.update(dict((var, rlz[var]) for var in rlz))

    # optimal point input and output spaces
    for objVar in self._objectiveVar:
      externalObjVal = rlz[objVar]*self._objMult[objVar]
      toExport[objVar] = externalObjVal
    toExport.update(self.denormalizeData(dict((var, rlz[var]) for var in self.toBeSampled)))
    # constants and functions
    toExport.update(self.constants)
    toExport.update(dict((var, rlz[var]) for var in self.dependentSample if var in rlz))
    # additional from inheritors
    toExport.update(self._addToSolutionExport(traj, rlz, acceptable))
    # check for anything else that solution export wants that rlz might provide
    for var in self._solutionExport.getVars():
      if var not in toExport and var in rlz:
        toExport[var] = rlz[var]
    # formatting
    toExport = dict((var, np.atleast_1d(val)) for var, val in toExport.items())
    # Register any vars solutionExport doesn't already know about (e.g. algorithm-specific
    # metrics from _addToSolutionExport, or bookkeeping vars carried over from the raw
    # realization) through the normal meta-variable machinery, rather than a bespoke list: this
    # keeps column order deterministic (insertion order) and keeps solutionExport's own
    # bookkeeping (_metavars/_orderedVars) as the single source of truth. printByDefault=False
    # keeps this data fully retained/accessible on solutionExport without forcing it into every
    # CSV printout; only the variables the user actually requested (via the DataObject's own
    # Input/Output nodes, or an explicit <what> request) get written.
    newVars = [key for key in toExport if key not in self._solutionExport.vars]
    if newVars:
      self._solutionExport.addExpectedMeta(newVars, overwrite=True, printByDefault=False)
    # Write solution data to solutionExport
    self._solutionExport.addRealization(toExport)

  def _addToSolutionExport(self, traj, rlz, acceptable):
    """
      Contributes additional entries to the solution export.
      Should be used by inheritors instead of overloading updateSolutionExport
      @ In, traj, int, trajectory which should be written
      @ In, rlz, dict, collected point
      @ In, acceptable, bool, acceptability of opt point
      @ Out, toAdd, dict, additional entries
    """
    return {}

  # END resolving potential opt points
  # * * * * * * * * * * * * * * * *

  def _cancelAssociatedJobs(self, traj, step=None):
    """
      Queues jobs to be cancelled based on opt run
      @ In, traj, int, trajectory identifier
      @ In, step, int, optional, iteration identifier (unused if not provided)
      @ Out, None
    """
    # generic tracking info: we want this trajectory, this step, all purposes
    ginfo = {'traj': traj}
    if step is not None:
      ginfo['step'] = step
    # remove them from the submission queue
    toRemove = []
    # NOTE use a queue lock here if taking samples in multithreading (not currently true)
    for point, info in self._submissionQueue:
      if all(item in info.items() for item in ginfo.items()):
        toRemove.append((point, info))
    for x in toRemove:
      try:
        self._submissionQueue.remove(x)
      except ValueError:
        pass  # it must have been submitted since we flagged it for removal
    # get prefixes of already-submitted jobs; get all matches, and pop them so we don't track them anymore
    prefixes = self.getPrefixFromIdentifier(ginfo, getAll=True, pop=True)
    self.raiseADebug(f'Canceling grad jobs for traj "{traj}" iteration "{"all" if step is None else step}":', prefixes)
    self._jobsToEnd.extend(prefixes)

  def initializeTrajectory(self, traj=None):
    """
      Sets up a new trajectory.
      @ In, traj, int, optional, label to use
      @ Out, traj, int, trajectory number
    """
    traj = Optimizer.initializeTrajectory(self, traj=traj)
    self._optPointHistory[traj] = deque(maxlen=self._maxHistLen)
    self.__stepCounter[traj] = -1  # allows 0-based counting
    self._rerunsSinceAccept[traj] = 0
    self._initializeStep(traj)

    return traj

  def _closeTrajectory(self, traj, action, reason, value):
    """
      Removes a trajectory from active space.
      @ In, traj, int, trajectory identifier
      @ In, action, str, method in which to close ('converge' or 'cancel')
      @ In, reason, str, reason for closure
      @ In, value, float, opt value obtained
      @ Out, None
    """
    Optimizer._closeTrajectory(self, traj, action, reason, value)
    # kill jobs associated with trajectory
    self._cancelAssociatedJobs(traj)
