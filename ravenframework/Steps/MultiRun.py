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
  MultiRun module
  This module contains the Step that is aimed to be employed when
  either Sampling or Optimization analyses are requested
  results of a RAVEN (or not) analysis.
  Created on May 6, 2021
  @author: alfoa
  supercedes Steps.py from alfoa (2/16/2013)
"""
#External Modules------------------------------------------------------------------------------------
import os
import time
import copy
import difflib
import hashlib
from collections import OrderedDict
#External Modules End--------------------------------------------------------------------------------

#Internal Modules------------------------------------------------------------------------------------
from .SingleRun import SingleRun
from .. import Models
from ..utils import utils, randomUtils
from ..utils import checkpointJournal as ckpt
from ..Runners import JournalRunner
from ..OutStreams import OutStreamEntity
#Internal Modules End--------------------------------------------------------------------------------


class MultiRun(SingleRun):
  """
    This class implements one step of the simulation where several runs are needed
  """
  def __init__(self):
    """
      Constructor
      @ In, None
      @ Out, None
    """
    super().__init__()
    self._samplerInitDict = {}          # dictionary that gets sent to the initialization of the sampler
    self.counter = 0                    # counter of the runs already performed
    self._outputCollectionLambda = None # lambda function list to collect the output without checking the type
    self.printTag = 'STEP MULTIRUN'
    self._journal = None                # CheckpointWriter recording this step, if the sampler asked for a checkpoint
    self._replay = None                 # CheckpointReader of the checkpoint to resume from, if any
    self._rngTracker = None             # RandomStateTracker for the checkpoint records
    self._liveBatches = {}              # batch id -> members of a batch in flight, to record each one as it finishes
    self._salvaged = {}                 # batch id -> recorded members of a resumed batch whose other members run again
    self._salvagedReady = []            # resumed batches whose members had all finished, to collect first

  def _localInputAndCheckParam(self, paramInput):
    """
      Specialized reading, input consistency check and initialization of what will not change during
      the whole life of the object
      @ In, paramInput, ParameterInput, node that represents the portion of the input that belongs to this Step class
      @ Out, None
    """
    SingleRun._localInputAndCheckParam(self,paramInput)
    if self.samplerType not in [item[0] for item in self.parList]:
      self.raiseAnError(IOError, 'Multi-run not possible without a sampler or optimizer!')

  def _initializeSampler(self, inDictionary):
    """
      Method to initialize the sampler
      @ In, inDictionary, dict, contains the list of instances (see Simulation)
      @ Out, None
    """
    if 'SolutionExport' in inDictionary:
      self._samplerInitDict['solutionExport']=inDictionary['SolutionExport']

    inDictionary[self.samplerType].initialize(**self._samplerInitDict)
    self.raiseADebug(f'for the role of sampler the item of class {inDictionary[self.samplerType].type} and name {inDictionary[self.samplerType].name} has been initialized')
    self.raiseADebug(f'Sampler initialization dictionary: {self._samplerInitDict}')

  def _localInitializeStep(self, inDictionary):
    """
      This is the API for the local initialization of the children classes of step
      The inDictionary contains the instances (or list of instances if more than one is allowed)
      for each possible role supported in the step (dictionary keywords)
      The role of _localInitializeStep is to call the initialize method if needed
      Remember after each initialization to put:
      self.raiseADebug('for the role "+key+" the item of class '+inDictionary['key'].type+' and name '+inDictionary['key'].name+' has been initialized')
      @ In, inDictionary, dict, the initialization dictionary
      @ Out, None
    """
    SingleRun._localInitializeStep(self, inDictionary)
    # check that no input data objects are also used as outputs?
    for out in inDictionary['Output']:
      if out.type not in ['PointSet', 'HistorySet', 'DataSet']:
        continue
      for inp in inDictionary['Input']:
        if inp.type not in ['PointSet', 'HistorySet', 'DataSet']:
          continue
        if inp == out:
          self.raiseAnError(IOError,'The same data object should not be used as both <Input> and <Output> in the same MultiRun step! ' \
              + f'Step: "{self.name}", DataObject: "{out.name}"')
    self.counter = 0
    self._samplerInitDict['externalSeeding'] = self.initSeed
    # the checkpoint captures the random state before the sampler initializes (and draws)
    self._openCheckpoint(inDictionary)
    self._initializeSampler(inDictionary)
    #generate lambda function list to collect the output without checking the type
    self._outputCollectionLambda = []
    # set up output collection lambdas
    for outIndex, output in enumerate(inDictionary['Output']):
      if not isinstance(output, OutStreamEntity):
        if 'SolutionExport' in inDictionary and output.name == inDictionary['SolutionExport'].name:
          self._outputCollectionLambda.append((lambda x:None, outIndex))
        else:
          self._outputCollectionLambda.append( (lambda x: inDictionary['Model'].collectOutput(x[0],x[1]), outIndex) )
      else:
        self._outputCollectionLambda.append((lambda x: x[1].addOutput(), outIndex))
    self._registerMetadata(inDictionary)
    self.raiseADebug(f'Generating input batch of size {inDictionary["jobHandler"].runInfoDict["batchSize"]}')
    # set up and run the first batch of samples
    # FIXME this duplicates a lot of code from _locatTakeAstepRun, which should be consolidated
    # first, check and make sure the model is ready
    model = inDictionary['Model']
    if isinstance(model,Models.ROM):
      if not model.amITrained:
        model.raiseAnError(RuntimeError, f'ROM model "{model.name}" has not been trained yet, so it cannot be sampled!'+\
                                        ' Use a RomTrainer step to train it.')
    if self._journal is not None:
      self._rngTracker = ckpt.RandomStateTracker()
    if self._replay is not None:
      # resuming: the initial submissions are regenerated by the checkpoint replay
      return
    for inputIndex in range(inDictionary['jobHandler'].runInfoDict['batchSize']):
      if inDictionary[self.samplerType].amIreadyToProvideAnInput():
        try:
          if self._submitNewInput(inDictionary[self.samplerType], inDictionary['Model'], inDictionary['Input'], inDictionary['Output'], inDictionary['jobHandler']):
            self.raiseAMessage(f'Submitted input {inputIndex+1}')
        except utils.NoMoreSamplesNeeded:
          self.raiseAMessage('Sampler returned "NoMoreSamplesNeeded".  Continuing...')

  @profile
  def _localTakeAstepRun(self, inDictionary):
    """
      This is the API for the local run of a step for the children classes
      @ In, inDictionary, dict, contains the list of instances (see Simulation)
      @ Out, None
    """
    jobHandler = inDictionary['jobHandler']
    model      = inDictionary['Model'     ]
    inputs     = inDictionary['Input'     ]
    outputs    = inDictionary['Output'    ]
    sampler    = inDictionary[self.samplerType]
    # check to make sure model can be run
    # first, if it's a ROM, check that it's trained
    if isinstance(model, Models.ROM):
      if not model.amITrained:
        model.raiseAnError(RuntimeError, f'ROM model "{model.name}" has not been trained yet, so it cannot be sampled!'+\
                                        ' Use a RomTrainer step to train it.')
    if self._replay is not None:
      self._replayCheckpoint(inDictionary)
    # Every reportDeltaTime seconds, write some debug information for this step.
    reportDeltaTime = 60.0
    nextReportTime = time.time() + reportDeltaTime
    # run step loop
    while True:
      # collect finished jobs
      if self._journal is None:
        finishedJobs = jobHandler.getFinished()
      else:
        # record each finished member of a batch as it finishes, so that a resume keeps it
        finishedJobs = jobHandler.getFinished(memberFinished=self._recordMember)
        if self._salvagedReady:
          finishedJobs = self._salvagedReady + finishedJobs
          self._salvagedReady = []

      for finishedJobObjs in finishedJobs:
        # NOTE: HERE WE RETRIEVE THE JOBS. IF BATCHING, THE ELEMENT IN finishedJobs is a LIST
        #       WE DO THIS in this way because:
        #           in case of BATCHING, the finalizeActualSampling method MUST BE called ONCE/BATCH
        #           otherwise, the finalizeActualSampling method MUST BE called ONCE/job
        isBatch = isinstance(finishedJobObjs, list)
        if isBatch and self._salvaged:
          # a resumed batch: the members recorded before the interruption first, in their recorded order
          finishedJobObjs = self._salvaged.pop(str(finishedJobObjs[0].groupId), []) + finishedJobObjs
        if self._journal is not None:
          rngFields = self._rngTracker.before()
          # record the evaluations as the model returned them, before any output collection edits them
          payload = ckpt.collectionPayload(finishedJobObjs if isBatch else [finishedJobObjs], isBatch)
        self._collectFinished(finishedJobObjs, sampler, model, inputs, outputs, jobHandler.reAddJob)
        # terminate jobs as requested by the sampler, in case they're not needed anymore
        # TODO is this a safe place to put this?
        # If it's placed after adding new jobs and IDs are re-used i.e. for failed tests,
        # -> then the new jobs will be killed if this is placed after new job submission!
        toEnd = list(sampler.getJobsToEnd(clear=True))
        if self._journal is not None:
          payload['cancel'] = list(toEnd)
          payload.update(rngFields)
          self._journal.append(b'C', payload)
          self._rngTracker.after()
          if isBatch:
            self._liveBatches.pop(str(finishedJobObjs[0].groupId), None)
        jobHandler.terminateJobs(toEnd)

        # add new jobs, for DET-type samplers
        # put back this loop (do not take it away again. it is NEEDED for NOT-POINT samplers(aka DET)). Andrea
        # NOTE for non-DET samplers, this check also happens outside this collection loop
        if sampler.onlySampleAfterCollecting:
          self._addNewRuns(sampler, model, inputs, outputs, jobHandler, inDictionary)
      # END for each collected finished run ...
      # If all of the jobs given to the job handler have finished, and the sampler
      # has nothing else to provide, then we are done with this step.
      if jobHandler.isFinished() and not sampler.amIreadyToProvideAnInput():
        self.raiseADebug(f'Sampling finished with {jobHandler.numSubmitted()} runs submitted, '
                         f'{jobHandler.numRunning()} jobs running, and {len(jobHandler.getFinishedNoPop())} '
                         'completed jobs waiting to be processed.')
        break
      currentTime = time.time()
      if currentTime > nextReportTime:
        nextReportTime = currentTime + reportDeltaTime
        numRunning = jobHandler.numRunning()
        numTotalRunning = jobHandler.numRunningTotal()
        self.raiseADebug((f"Continuing to run. isFinished: {jobHandler.isFinished()} "
                          f"running: {numRunning} rest running: {numTotalRunning - numRunning} "
                          f"unclaimed runs: {len(jobHandler.getFinishedNoPop())} "
                          f"queued: {jobHandler._numQueuedTotal()}"))
      # Note: calling amIreadyToProvideAnInput can change results,
      # but might be helpful for debugging sometimes
      # "sampler ready with input: %r" sampler.amIreadyToProvideAnInput()
      if not sampler.onlySampleAfterCollecting:
        # NOTE for some reason submission outside collection breaks the DET
        # however, it is necessary i.e. batch sampling
        self._addNewRuns(sampler, model, inputs, outputs, jobHandler, inDictionary, verbose=False)
      time.sleep(self.sleepTime)
    # END while loop that runs the step iterations (collection and submission-for-DET)
    if self._journal is not None:
      self._journal.append(b'E', {'failed': [job.identifier for job in self.failedRuns]})
      self._journal.close()
      self.raiseAMessage(f'Checkpoint "{self._journal.path}" complete ({self._journal.numRecords} records).')
    # if any collected runs failed, let the sampler treat them appropriately, and any other closing-out actions
    sampler.finalizeSampler(self.failedRuns)

  def _collectFinished(self, finishedJobObjs, sampler, model, inputs, outputs, resubmit):
    """
      Sends finished job(s) to the step outputs and to the sampler, handling failures and repetitions.
      Shared by the live loop and the checkpoint replay, so both build the outputs and the sampler
      state the same way.
      @ In, finishedJobObjs, Runner or list(Runner), one job, or one finished batch
      @ In, sampler, Sampler, the step's sampler/optimizer
      @ In, model, Model, the step's model
      @ In, inputs, list, the step inputs
      @ In, outputs, list, the step outputs
      @ In, resubmit, callable, called with a failed job that must be run again
      @ Out, None
    """
    # FIXME: THE BATCH STRATEGY IS TOO INTRUSIVE. A MORE ELEGANT WAY NEEDS TO BE FOUND (E.G. REALIZATION OBJECT)
    if isinstance(finishedJobObjs, list):
      finishedJobList = finishedJobObjs
      self.raiseADebug(f'BATCHING: Collecting JOB batch named "{finishedJobList[0].groupId}".')
    else:
      finishedJobList = [finishedJobObjs]
    currentFailures = []
    for finishedJob in finishedJobList:
      finishedJob.trackTime('step_collected')
      # update number of collected runs
      self.counter += 1
      # collect run if it succeeded
      if finishedJob.getReturnCode() == 0:
        for myLambda, outIndex in self._outputCollectionLambda:
          myLambda([finishedJob,outputs[outIndex]])
          self.raiseAMessage(f'Just collected job {finishedJob.identifier} and sent to output "{outputs[outIndex].name}"')
      # pool it if it failed, before we loop back to "while True" we'll check for these again
      else:
        self.raiseAMessage(f'the job "{finishedJob.identifier}" has failed.')
        if self.failureHandling['fail']:
          # is this sampler/optimizer able to handle failed runs? If not, add the failed run in the pool
          if not sampler.ableToHandelFailedRuns:
            # add run to a pool that can be sent to the sampler later
            self.failedRuns.append(copy.copy(finishedJob))
        else:
          if finishedJob.identifier not in self.failureHandling['jobRepetitionPerformed']:
            self.failureHandling['jobRepetitionPerformed'][finishedJob.identifier] = 1
          if self.failureHandling['jobRepetitionPerformed'][finishedJob.identifier] <= self.failureHandling['repetitions']:
            # we re-add the failed job
            resubmit(finishedJob)
            self.raiseAWarning('As prescribed in the input, trying to re-submit the job "'+finishedJob.identifier+'". Trial '+
                             str(self.failureHandling['jobRepetitionPerformed'][finishedJob.identifier]) +'/'+str(self.failureHandling['repetitions']))
            self.failureHandling['jobRepetitionPerformed'][finishedJob.identifier] += 1
          else:
            # is this sampler/optimizer able to handle failed runs? If not, add the failed run in the pool
            if not sampler.ableToHandelFailedRuns:
              self.failedRuns.append(copy.copy(finishedJob))
            self.raiseAWarning('The job "'+finishedJob.identifier+'" has been submitted '+ str(self.failureHandling['repetitions'])+' times, failing all the times!!!')
        if sampler.ableToHandelFailedRuns:
          self.raiseAWarning('The sampler/optimizer "'+sampler.type+'" is able to handle failed runs!')
        #collect the failed job index from the list
        currentFailures.append(finishedJobList.index(finishedJob))
    if currentFailures:
      # In the previous approach, the job was removed directly in the list of jobs on which we were iterating,
      # determining a messing-up of the loop. Since now we collect only the indices
      # I need to reverse it so I can remove the jobs starting from the last and back.
      # For example, if currentFailures=[0,2,4] If we do not sort it (i.e. correntFailures = [4,2,0])
      # when we start removing the jobs from the list we would mess up the indices...=> If I remove 0 first,
      # then the index 2 should become 1 and index 4 should become 3 (and so on)
      currentFailures.sort(reverse=True)
      for idx in currentFailures:
        finishedJobList.pop(idx)

    if isinstance(finishedJobObjs, list): # TODO: should be consistent, if no batching should batch size be 1 or 0 ?
      # if sampler claims it's batching, then only collect once, since it will collect the batch
      # together, not one-at-a-time
      # FIXME: IN HERE WE SEND IN THE INSTANCE OF THE FIRST JOB OF A BATCH
      # FIXME: THIS IS DONE BECAUSE CURRENTLY SAMPLERS/OPTIMIZERS RETRIEVE SOME INFO from the Runner instance but it can be
      # FIXME: dangerous if the sampler/optimizer requires info from each job. THIS MUST BE FIXED.
      if finishedJobList:
        sampler.finalizeActualSampling(finishedJobList[0],model,inputs)
    else:
      # sampler isn't intending to batch, so we send them in one-at-a-time as per normal
      for finishedJob in finishedJobList:
        # finalize actual sampler
        sampler.finalizeActualSampling(finishedJob,model,inputs)
    for finishedJob in finishedJobList:
      finishedJob.trackTime('step_finished')

  def _addNewRuns(self, sampler, model, inputs, outputs, jobHandler, inDictionary, verbose=True):
    """
      Checks for open spaces and adds new runs to jobHandler queue (via model.submit currently)
      @ In, sampler, Sampler, the sampler in charge of generating the sample
      @ In, model, Model, the model in charge of evaluating the sample
      @ In, inputs, object, the raven object used as the input in this step
        (i.e., a DataObject, File, or Database, I guess? Maybe these should all
        inherit from some base "Data" so that we can ensure a consistent
        interface for these?)
      @ In, outputs, object, the raven object used as the output in this step
        (i.e., a DataObject, File, or Database, I guess? Maybe these should all
        inherit from some base "Data" so that we can ensure a consistent
        interface for these?)
      @ In, jobHandler, object, the raven object used to handle jobs
      @ In, inDictionary, dict, additional step objects map
      @ In, verbose, bool, optional, if True print DEBUG statements
      @ Out, None
    """
    isEnsemble = isinstance(model, Models.EnsembleModel)
    # In order to ensure that the queue does not grow too large, we will
    # employ a threshold on the number of jobs the jobHandler can take,
    # in addition, we cannot provide more jobs than the sampler can provide.
    # So, we take the minimum of these two values.
    if verbose:
      self.raiseADebug('Testing if the sampler is ready to generate a new input')
    for _ in range(min(jobHandler.availability(isEnsemble), sampler.endJobRunnable())):
      if sampler.amIreadyToProvideAnInput():
        try:
          self._submitNewInput(sampler, model, inputs, outputs, jobHandler)
        except utils.NoMoreSamplesNeeded:
          self.raiseAMessage(' ... Sampler returned "NoMoreSamplesNeeded".  Continuing...')
          break
      else:
        if verbose:
          self.raiseADebug(' ... sampler has no new inputs currently.')
        break
    else:
      if verbose:
        self.raiseADebug(' ... no available JobHandler spots currently (or the Sampler is done.)')

  def _submitNewInput(self, sampler, model, inputs, outputs, jobHandler):
    """
      Asks the sampler for a new input, records it in the checkpoint (if any) and submits it.
      @ In, sampler, Sampler, the sampler in charge of generating the sample
      @ In, model, Model, the model in charge of evaluating the sample
      @ In, inputs, list, the step inputs
      @ In, outputs, list, the step outputs
      @ In, jobHandler, JobHandler, the raven object used to handle jobs
      @ Out, submitted, bool, True if a new run was submitted to the model (False for a restart point)
    """
    rngFields = self._rngTracker.before() if self._journal is not None else None
    newInput = self._findANewInputToRun(sampler, model, inputs, outputs, jobHandler)
    kwargs = copy.deepcopy(sampler.inputInfo)
    if self._journal is not None:
      payload = ckpt.submissionPayload(kwargs, restartHit=newInput is None)
      payload.update(rngFields)
      self._journal.append(b'S', payload)
      self._rngTracker.after()
    if newInput is None:
      return False
    if self._journal is not None and kwargs.get('batchMode', False):
      self._registerLiveBatch(kwargs)
    model.submit(newInput, sampler.type, jobHandler, **kwargs)
    return True

  def _registerLiveBatch(self, kwargs, positions=None):
    """
      Registers a batch about to be submitted, so that each member is recorded as it finishes.
      @ In, kwargs, dict, the inputInfo passed to model.submit (its members are the objects the model uses)
      @ In, positions, list(int), optional, index of each member in the batch the optimizer submitted
        (a resumed batch submits only the members that had not finished); default: all, in order
      @ Out, None
    """
    members = kwargs['batchInfo']['batchRealizations']
    self._liveBatches[str(kwargs['batchInfo']['batchId'])] = {
        'members': members,
        # the models' runners share these objects, which identifies a finished member exactly
        'sampled': [member.get('SampledVars') for member in members],
        'positions': list(range(len(members))) if positions is None else list(positions),
        'reported': set()}

  def _recordMember(self, job):
    """
      Records a finished member of a batch (JobHandler.getFinished callback), before its batch is
      complete, so that a resumed run reuses it instead of running it again.
      @ In, job, Runner, the finished member
      @ Out, None
    """
    batch = self._liveBatches.get(str(job.groupId))
    if batch is None:
      return
    index = self._memberIndex(batch, job)
    batch['reported'].add(index)
    job.journalRun = batch['positions'][index]
    self._journal.append(b'J', ckpt.memberPayload(job, job.journalRun))

  @staticmethod
  def _memberIndex(batch, job):
    """
      Finds which submitted member of a batch a finished job is.
      @ In, batch, dict, registered batch (see _registerLiveBatch)
      @ In, job, Runner, the finished member
      @ Out, index, int, index of the member in the submitted batch
    """
    metadata = job.getMetadata() or {}
    free = [index for index in range(len(batch['members'])) if index not in batch['reported']]
    sampled = metadata.get('SampledVars')
    for index in free:
      if batch['sampled'][index] is sampled:
        return index
    # models that copy the sampled values: the run number within the batch, else the sampled values
    # (members with equal sampled values are interchangeable)
    batchRun = metadata.get('batchRun')
    for index in free:
      if batchRun is not None and batch['members'][index].get('batchRun') == batchRun:
        return index
    key = ckpt.varsKey(metadata)
    for index in free:
      if ckpt.varsKey(batch['members'][index]) == key:
        return index
    return free[0]

  def _findANewInputToRun(self, sampler, model, inputs, outputs, jobHandler, replay=False):
    """
      Repeatedly calls Sampler until a new run is found or "NoMoreSamplesNeeded" is raised.
      @ In, sampler, Sampler, the sampler in charge of generating the sample
      @ In, model, Model, the model in charge of evaluating the sample
      @ In, inputs, object, the raven object used as the input in this step
        (i.e., a DataObject, File, or Database, I guess? Maybe these should all
        inherit from some base "Data" so that we can ensure a consistent
        interface for these?)
      @ In, outputs, object, the raven object used as the output in this step
        (i.e., a DataObject, File, or Database, I guess? Maybe these should all
        inherit from some base "Data" so that we can ensure a consistent
        interface for these?)
      @ In, jobHandler, object, the raven object used to handle jobs
      @ In, replay, bool, optional, if True (checkpoint replay) return what the sampler found without
        handing a restart point to the jobHandler
      @ Out, newInp, list, list containing the new inputs (or None if a restart);
        if replay, tuple (found, newInp) as returned by the sampler
    """
    # The value of "found" determines what the Sampler is ready to provide.
    #  case 0: a new sample has been discovered and can be run, and newInp is a new input list.
    #  case 1: found the input in restart, and newInp is a realization dictionary of data to use
    found, newInp = sampler.generateInput(model,inputs)
    if replay:
      return found, newInp
    if found == 1:
      kwargs = copy.deepcopy(sampler.inputInfo)
      # "submit" the finished run
      jobHandler.addFinishedJob(newInp, metadata=kwargs)
      return None
      # NOTE: we return None here only because the Sampler's "counter" is not correctly passed
      # through if we add several samples at once through the restart. If we actually returned
      # a Realization object from the Sampler, this would not be a problem. - talbpaul
    return newInp

  ##############
  # Checkpoint #
  ##############
  def _openCheckpoint(self, inDictionary):
    """
      Opens the checkpoint journal of this step if the sampler asked for one: reads the checkpoint
      to resume from (if any), checks that it belongs to this step and optimizer, sets the random
      state the recorded run started from, and starts recording.
      @ In, inDictionary, dict, the step entities
      @ Out, None
    """
    self._journal = None
    self._replay = None
    self._rngTracker = None
    self._liveBatches = {}
    self._salvaged = {}
    self._salvagedReady = []
    sampler = inDictionary[self.samplerType]
    settings = sampler.getCheckpointSettings() if hasattr(sampler, 'getCheckpointSettings') else None
    if settings is None:
      return
    runInfo = inDictionary['jobHandler'].runInfoDict
    path = settings['file'] if settings['file'] else f'{self.name}.{sampler.name}.ravenckpt'
    path = os.path.normpath(os.path.join(runInfo['WorkingDir'], os.path.expanduser(path)))
    resume = settings['resume']
    exists = os.path.isfile(path)
    if resume == 'yes' and not exists:
      self.raiseAnError(IOError, f'<checkpoint><resume>yes</resume> was requested for optimizer "{sampler.name}", '
                                 f'but the checkpoint file "{path}" does not exist.')
    identity = sampler.getCheckpointIdentity()
    model = inDictionary['Model']
    header = {'created': ckpt.nowIso(),
              'software': ckpt.softwareInfo(),
              'step': self.name,
              'optimizer': identity,
              'optimizerInput': sampler.getCheckpointInputText(),
              'model': self._checkpointModelIdentity(model),
              'targetEvaluation': self._checkpointTargetVariables(sampler)}
    if resume == 'yes' or (resume == 'auto' and exists):
      try:
        reader = ckpt.CheckpointReader(path)
      except ckpt.CheckpointError as err:
        self.raiseAnError(type(err), str(err))
      self._checkCheckpointHeader(reader, header, path)
      if reader.tornBytes:
        self.raiseAMessage(f'Checkpoint "{path}": dropped an incomplete last record ({reader.tornBytes} bytes, '
                           'from an interrupted write); the run continues from the record before it.')
      start = reader.header['rngStart']
      if randomUtils.stateDigest() != reader.header['rngStartDigest']:
        randomUtils.setFullState(start)
        self.raiseAMessage('The random state at the start of this step differs from the recorded run '
                           '(for example after a change to an earlier step); the recorded state was restored.')
      header['rngStart'] = start
      header['rngStartDigest'] = reader.header['rngStartDigest']
      header['resumedFrom'] = {'created': reader.header.get('created'), 'records': len(reader)}
      self._replay = reader
      self.raiseAMessage(f'Resuming optimizer "{sampler.name}" from checkpoint "{path}" ({len(reader)} records).')
    else:
      header['rngStart'] = randomUtils.getFullState()
      header['rngStartDigest'] = randomUtils.stateDigest()
      if exists:
        self.raiseAMessage(f'Starting a new checkpoint "{path}"; the existing file is kept as "{path}.prev".')
    self._journal = ckpt.CheckpointWriter(path, header)
    if self._replay is None:
      self._journal.promote()

  def _checkCheckpointHeader(self, reader, header, path):
    """
      Quick structural checks of a checkpoint against the current step and optimizer, for early
      and clear messages. Whether the recorded history is valid is decided by the replay.
      @ In, reader, CheckpointReader, checkpoint to resume from
      @ In, header, dict, header the current run would write
      @ In, path, str, checkpoint path
      @ Out, None
    """
    old = reader.header
    if old.get('step') != header['step']:
      self.raiseAnError(ckpt.CheckpointMismatch, f'Checkpoint "{path}" was written by step "{old.get("step")}", '
                                                 f'not by step "{header["step"]}".')
    for key in ('class', 'variables', 'objectives', 'minMax'):
      recorded = old.get('optimizer', {}).get(key)
      current = header['optimizer'][key]
      if recorded != current:
        self.raiseAnError(ckpt.CheckpointMismatch, f'Checkpoint "{path}" does not match the optimizer: '
                                                   f'"{key}" is {recorded} in the checkpoint and {current} in the input.')
    if old.get('model') != header['model']:
      self.raiseAWarning(f'The model differs from the one that wrote checkpoint "{path}" '
                         f'(recorded {old.get("model")}, now {header["model"]}). The recorded evaluations are '
                         'reused as they are; start a new run if the model changed what it computes.')

  def _checkpointModelIdentity(self, model):
    """
      Identity of the model for the checkpoint header (informational: a change gives a warning).
      @ In, model, Model, the step's model
      @ Out, identity, dict, JSON-serializable identity
    """
    identity = {'class': type(model).__name__, 'name': model.name}
    module = getattr(getattr(model, 'sim', None), '__file__', None)
    if module is not None and os.path.isfile(module):
      with open(module, 'rb') as handle:
        identity['moduleDigest'] = hashlib.sha256(handle.read()).hexdigest()[:16]
    executable = getattr(model, 'executable', None)
    if executable:
      identity['executable'] = os.path.basename(str(executable))
    return identity

  def _checkpointTargetVariables(self, sampler):
    """
      Variables of the optimizer's TargetEvaluation, for the checkpoint header.
      @ In, sampler, Sampler, the step's optimizer
      @ Out, variables, list(str), variable names
    """
    entries = getattr(sampler, 'assemblerDict', {}).get('TargetEvaluation', [])
    if not entries or not hasattr(entries[0][3], 'getVars'):
      return []
    return list(entries[0][3].getVars())

  def _checkpointDiverged(self, index, message, sampler):
    """
      Raises the error for a checkpoint whose replay does not reproduce the recorded history.
      @ In, index, int, record index
      @ In, message, str, what differs
      @ In, sampler, Sampler, the step's optimizer
      @ Out, None
    """
    old = self._replay.header
    text = (f'Resuming from checkpoint "{self._replay.path}" failed at record {index} of {len(self._replay)} '
            f'(after {self.counter} collected runs): {message}. The current input or code makes a different '
            'decision than the recorded run did at this point, so the run cannot be resumed from this checkpoint; '
            'restore the input of the recorded run, or start a new run.')
    oldText = old.get('optimizerInput', '')
    newText = sampler.getCheckpointInputText()
    if oldText and oldText != newText:
      diff = difflib.unified_diff(oldText.splitlines(), newText.splitlines(), 'recorded input', 'current input', lineterm='')
      text += '\nChanges in the optimizer input:\n' + '\n'.join(diff)
    oldRaven = old.get('software', {}).get('raven', {})
    newRaven = ckpt.softwareInfo()['raven']
    if oldRaven != newRaven:
      text += f'\nRAVEN when recorded: {oldRaven}; now: {newRaven}.'
    self.raiseAnError(ckpt.CheckpointDiverged, text)

  def _replayCheckpoint(self, inDictionary):
    """
      Rebuilds the optimizer, its random state, the SolutionExport and the step outputs by sending the
      recorded events through the same code as a live run. The model is not run: each recorded
      evaluation is served from the checkpoint. Every regenerated submission is checked against the
      recorded one. Runs that were submitted but not collected when the recorded run stopped are
      submitted again at the end.
      @ In, inDictionary, dict, the step entities
      @ Out, None
    """
    jobHandler = inDictionary['jobHandler']
    model      = inDictionary['Model'     ]
    inputs     = inDictionary['Input'     ]
    outputs    = inDictionary['Output'    ]
    sampler    = inDictionary[self.samplerType]
    reader = self._replay
    submissions = []          # per replayed S record: the regenerated input, its kwargs and its runs
    open_ = OrderedDict()     # (submission, run) -> (prefix, key) of runs submitted and not yet finished
    batches = {}              # batch id -> index of the submission of that batch
    finished = ckpt.FinishedMembers()  # recorded members (J records) of batches not collected yet
    cancelled = set()
    replayedRuns = 0
    stoppedAt = None

    def reopen(job):
      """
        Marks a failed run that the step submits again as in flight.
        @ In, job, JournalRunner, the failed run
        @ Out, None
      """
      open_[job.journalSlot] = job.journalPrefixKey

    def take(prefix, key):
      """
        Finds the open run a recorded job belongs to: same prefix and key, else the first with the
        same prefix (the members of a batch share their prefix).
        @ In, prefix, str, recorded prefix
        @ In, key, str, recorded run key
        @ Out, slot, tuple or None, (submission, run) index
      """
      fallback = None
      for slot, (openPrefix, openKey) in open_.items():
        if openPrefix == prefix:
          if openKey == key:
            return slot
          if fallback is None:
            fallback = slot
      return fallback

    def serve(job, slot, prefixKey, batch):
      """
        Builds the runner that serves a recorded evaluation.
        @ In, job, dict, recorded job (C entry or J payload)
        @ In, slot, tuple, (submission, run) index
        @ In, prefixKey, tuple, (prefix, key) of the run, to reopen it if it failed
        @ In, batch, bool, True if the run is a member of a batch
        @ Out, runner, JournalRunner, the runner
      """
      submission = submissions[slot[0]]
      if job.get('lossy'):
        self._checkLossy(job, outputs, sampler)
      runner = JournalRunner(ckpt.decodeValue(job['eval']), job['rc'], identifier=job['id'],
                             metadata=submission['members'][slot[1]])
      runner.journalSlot = slot
      runner.journalPrefixKey = prefixKey
      if batch:
        runner.groupId = submission['kwargs']['batchInfo']['batchId']
        runner.journalRun = slot[1]
      return runner

    for index in range(len(reader)):
      kind, payload = reader.record(index)
      if kind == 'S':
        if not sampler.amIreadyToProvideAnInput():
          stoppedAt = index
          break
        if not ckpt.RandomStateTracker.replay(payload):
          self._checkpointDiverged(index, 'the random-number state before this submission differs from the recorded one', sampler)
        try:
          found, newInput = self._findANewInputToRun(sampler, model, inputs, outputs, jobHandler, replay=True)
        except utils.NoMoreSamplesNeeded:
          stoppedAt = index
          break
        kwargs = copy.deepcopy(sampler.inputInfo)
        difference = ckpt.compareSubmission(payload, kwargs)
        if difference is not None:
          self._checkpointDiverged(index, difference, sampler)
        members = ckpt.submissionMembers(kwargs)
        submissions.append({'input': newInput, 'kwargs': kwargs, 'restartHit': found == 1, 'members': members})
        subIndex = len(submissions) - 1
        for runIndex, member in enumerate(members):
          open_[(subIndex, runIndex)] = (str(member.get('prefix')), ckpt.memberKey(member))
        if kwargs.get('batchMode', False) and 'batchInfo' in kwargs:
          batches[str(kwargs['batchInfo']['batchId'])] = subIndex
        self._rngTracker.after()
      elif kind == 'J':
        # a member of a batch that finished; its batch is collected by a later C record, if any
        slot = (batches.get(payload['group']), payload['run'])
        if slot not in open_:
          self._checkpointDiverged(index, f'the record of finished run {payload["run"]} of batch "{payload["group"]}" '
                                          'matches no regenerated run still in flight (recorded twice?)', sampler)
        payload['slot'] = slot
        payload['prefixKey'] = open_.pop(slot)
        try:
          finished.add(payload)
        except ckpt.CheckpointDiverged as err:
          self._checkpointDiverged(index, str(err), sampler)
      elif kind == 'C':
        if not ckpt.RandomStateTracker.replay(payload):
          self._checkpointDiverged(index, 'the random-number state before this collection differs from the recorded one', sampler)
        runners = []
        if payload['batch']:
          try:
            members = finished.collect(payload)
          except ckpt.CheckpointDiverged as err:
            self._checkpointDiverged(index, str(err), sampler)
          for member in members:
            runners.append(serve(member, member['slot'], member['prefixKey'], True))
        else:
          for job in payload['jobs']:
            slot = take(job['prefix'], job['key'])
            if slot is None:
              self._checkpointDiverged(index, f'the recorded collection of run "{job["prefix"]}" has no regenerated submission', sampler)
            runners.append(serve(job, slot, open_.pop(slot), False))
        replayedRuns += len(runners)
        self._collectFinished(runners if payload['batch'] else runners[0], sampler, model, inputs, outputs, reopen)
        toEnd = list(sampler.getJobsToEnd(clear=True))
        if toEnd != payload['cancel']:
          self._checkpointDiverged(index, f'the optimizer cancels runs {toEnd}, the recorded run cancelled {payload["cancel"]}', sampler)
        cancelled.update(toEnd)
        self._rngTracker.after()
      else:
        # the end of the recorded step; the current input decides whether this run ends here too
        continue
      self._journal.appendRaw(*reader.raw(index))
    self._journal.promote()
    numReplayed = self._journal.numRecords
    if stoppedAt is not None:
      self.raiseAMessage(f'Under the current input the optimizer ends before record {stoppedAt} of the checkpoint; '
                         f'the remaining {len(reader) - stoppedAt} records are not used (they are kept in "{self._journal.path}.prev").')
    # members of interrupted batches that had finished: served from the checkpoint with their batch
    salvaged = OrderedDict()
    for group, members in finished.pending().items():
      subIndex = batches[group]
      if str(submissions[subIndex]['members'][0].get('prefix')) not in cancelled:
        salvaged[subIndex] = [serve(member, member['slot'], member['prefixKey'], True) for member in members]
    # submit again the runs that were in flight when the recorded run stopped
    inFlight = OrderedDict()
    for (subIndex, runIndex), (prefix, _) in open_.items():
      if prefix not in cancelled:
        inFlight.setdefault(subIndex, []).append(runIndex)
    for subIndex, runners in salvaged.items():
      if subIndex in inFlight:
        self._salvaged[str(runners[0].groupId)] = runners
      else:
        # every member had finished: the batch is collected first by the step loop
        self._salvagedReady.append(runners)
    for subIndex, runIndices in inFlight.items():
      submission = submissions[subIndex]
      kwargs = submission['kwargs']
      if submission['restartHit']:
        jobHandler.addFinishedJob(submission['input'], metadata=kwargs)
        continue
      if kwargs.get('batchMode', False) and len(runIndices) != len(submission['members']):
        kwargs = dict(kwargs)
        members = [submission['members'][runIndex] for runIndex in runIndices]
        kwargs['batchInfo'] = dict(kwargs['batchInfo'], nRuns=len(members), batchRealizations=members)
      kwargs = copy.deepcopy(kwargs)
      if kwargs.get('batchMode', False):
        self._registerLiveBatch(kwargs, positions=runIndices)
      model.submit(submission['input'], sampler.type, jobHandler, **kwargs)
    numInFlight = sum(len(runIndices) for runIndices in inFlight.values())
    numSalvaged = sum(len(runners) for runners in salvaged.values())
    self.raiseAMessage(f'Replayed {numReplayed} checkpoint records ({replayedRuns} recorded evaluations, '
                       f'the model was not run for them); {numInFlight} run(s) that were in flight are submitted again'
                       + (f', {numSalvaged} finished run(s) of interrupted batches are reused.' if numSalvaged else '.'))
    # the live loop asks for new runs right after each collection; the recorded run may have stopped
    # before (or while) doing so after its last collection
    if sampler.onlySampleAfterCollecting:
      self._addNewRuns(sampler, model, inputs, outputs, jobHandler, inDictionary)
    self._replay = None

  def _checkLossy(self, job, outputs, sampler):
    """
      Refuses a recorded evaluation if a value an output needs could not be recorded exactly.
      @ In, job, dict, recorded job
      @ In, outputs, list, step outputs
      @ In, sampler, Sampler, the step's optimizer
      @ Out, None
    """
    names = set(path.split('.', 1)[-1].split('[', 1)[0] for path in job['lossy'])
    dataObjects = [out for out in outputs if hasattr(out, 'getVars')]
    target = getattr(sampler, '_targetEvaluation', None)
    if target is not None and hasattr(target, 'getVars'):
      dataObjects.append(target)
    for data in dataObjects:
      needed = names.intersection(data.getVars())
      if needed:
        self.raiseAnError(ckpt.CheckpointIncomplete, f'The checkpoint could not record the value(s) {sorted(needed)} '
                                                     f'of run "{job["prefix"]}", which DataObject "{data.name}" needs.')

  def flushStep(self):
    """
      Reset Step attributes to allow rerunning a workflow
      @ In, None
      @ Out, None
    """
    super().flushStep()
    self._samplerInitDict = {}
    self.counter = 0
    self._outputCollectionLambda = None
    self._journal = None
    self._replay = None
    self._rngTracker = None
    self._liveBatches = {}
    self._salvaged = {}
    self._salvagedReady = []
