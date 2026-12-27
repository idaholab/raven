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
  Generates documentation from base classes. WIP.
   - talbpw, 2020
"""

# get driver and path and import it, to get RAVEN paths correct
import os
import sys
ravenDir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
sys.path.append(ravenDir)
try:
  import ravenframework.Driver
except Exception as e:
  print('\nWe did not find the modules needed for RAVEN; maybe the conda env is not activated?')
  raise e
sys.path.pop()

from ravenframework.utils.InputData import wrapText, removeTrailingWhitespace
from ravenframework.utils.InputData import _escUnderscore as escapeUnderscore

def insertSolnExport(tex, obj):
  """
    Inserts solution export blurb into tex.
    @ In, tex, str, LaTeX
    @ In, obj, object, identity being written
    @ Out, tex, str, modified tex
  """
  solnVars = obj.getSolutionExportVariableNames()
  if not solnVars:
    return tex
  msg = r"""\vspace{7pt} \\When used as part of a \xmlNode{MultiRun} step, this entity provides
        additional information through the \xmlNode{SolutionExport} DataObject. The
        following variables can be requested within the \xmlNode{SolutionExport}:
        \begin{itemize}
        """
  for var, desc in solnVars.items():
    var = var.replace('_', '\_')
    var = var.replace('{', '\{')
    var = var.replace('}', '\}')
    msg += r"""  \item \texttt{""" + var + r"""}: """ + desc + r"""
           """
  msg += r"""
         \end{itemize}"""

  split = tex.split('\n')
  for l, line in enumerate(split):
    if 'node recognizes the following parameters' in line:
      split.insert(l-1, msg)
      break
  tex = '\n'.join(split)
  return tex

# examples
minimalGradientDescent = r"""
\hspace{24pt}
Gradient Descent Example:
\begin{lstlisting}[style=XML]
<Optimizers>
  ...
  <GradientDescent name="opter">
    <objective>ans</objective>
    <variable name="x">
      <distribution>x_dist</distribution>
      <initial>-2</initial>
    </variable>
    <variable name="y">
      <distribution>y_dist</distribution>
      <initial>2</initial>
    </variable>
    <samplerInit>
      <limit>100</limit>
    </samplerInit>
    <gradient>
      <FiniteDifference/>
    </gradient>
    <stepSize>
      <GradientHistory/>
    </stepSize>
    <acceptance>
      <Strict/>
    </acceptance>
    <TargetEvaluation class="DataObjects" type="PointSet">optOut</TargetEvaluation>
  </GradientDescent>
  ...
</Optimizers>
\end{lstlisting}

"""

minimalSimulatedAnnealing = r"""
\hspace{24pt}
Simulated Annealing Example:
\begin{lstlisting}[style=XML]
  <Optimizers>
    ...
    <SimulatedAnnealing name="simOpt">
      <samplerInit>
        <limit>2000</limit>
        <initialSeed>42</initialSeed>
        <writeSteps>every</writeSteps>
        <type>min</type>
      </samplerInit>
      <convergence>
        <objective>1e-6</objective>
        <temperature>1e-20</temperature>
        <persistence>1</persistence>
      </convergence>
      <coolingSchedule>
        <exponential>
          <alpha>0.94</alpha>
        </exponential>
      </coolingSchedule>
      <variable name="x">
        <distribution>beale_dist</distribution>
        <initial>-2.5</initial>
      </variable>
      <variable name="y">
        <distribution>beale_dist</distribution>
        <initial>3.5</initial>
      </variable>
      <objective>ans</objective>
      <TargetEvaluation class="DataObjects" type="PointSet">optOut</TargetEvaluation>
    </SimulatedAnnealing>
    ...
  </Optimizers>
\end{lstlisting}

"""
minimalGeneticAlgorithm = r"""
\hspace{24pt}
Genetic Algorithm Example:
\begin{lstlisting}[style=XML]
  <Optimizers>
    ...
    <GeneticAlgorithm name="GAopt">
      <samplerInit>
        <limit>50</limit>
        <initialSeed>42</initialSeed>
        <writeSteps>every</writeSteps>
      </samplerInit>

      <GAparams>
        <populationSize>10</populationSize>
        <parentSelection>rouletteWheel</parentSelection>
        <reproduction>
          <crossover type="onePointCrossover">
            <points>3</points>
            <crossoverProb>0.8</crossoverProb>
          </crossover>
          <mutation type="swapMutator">
            <locs>2,5</locs>
            <mutationProb>0.9</mutationProb>
          </mutation>
        </reproduction>
        <fitness type="invLinear">
          <a>2.0</a>
          <b>1.0</b>
        </fitness>
        <survivorSelection>fitnessBased</survivorSelection>
      </GAparams>

      <convergence>
        <objective>56</objective>
      </convergence>

      <variable name="x1">
        <distribution>uniform_dist_woRepl_1</distribution>
        <initial>1,2,3,4,5,6,7,8,9,10</initial>
      </variable>

      <variable name="x2">
        <distribution>uniform_dist_woRepl_1</distribution>
        <initial>2,3,4,5,6,7,8,9,10,1</initial>
      </variable>

      <variable name="x3">
        <distribution>uniform_dist_woRepl_1</distribution>
        <initial>3,4,5,6,7,8,9,10,1,2</initial>
      </variable>

      <variable name="x4">
        <distribution>uniform_dist_woRepl_1</distribution>
        <initial>4,5,6,7,8,9,10,1,2,3</initial>
      </variable>

      <variable name="x5">
        <distribution>uniform_dist_woRepl_1</distribution>
        <initial>5,6,7,8,9,10,1,2,3,4</initial>
      </variable>

      <variable name="x6">
        <distribution>uniform_dist_woRepl_1</distribution>
        <initial>6,7,8,9,10,1,2,3,4,5</initial>
      </variable>

      <objective>ans</objective>
      <TargetEvaluation class="DataObjects" type="PointSet">optOut</TargetEvaluation>
    </GeneticAlgorithm>
    ...
  </Optimizers>
\end{lstlisting}
"""

minimalMultiObjectiveGeneticAlgorithm = r"""
\hspace{24pt}
Multiobjective Genetic Algorithm Example (NSGA-II):
\begin{lstlisting}[style=XML]
  <Optimizers>
    <MultiObjectiveGeneticAlgorithm name="GAopt" type="NSGA-II">
      <samplerInit>
        <limit>15</limit>
        <initialSeed>42</initialSeed>
        <writeSteps>every</writeSteps>
        <type>min,min</type>
      </samplerInit>

      <GAparams>
        <populationSize>10</populationSize>
        <parentSelection>tournamentSelection</parentSelection>
        <reproduction>
          <crossover type="sbxCrossover">
            <crossoverProb>0.9</crossoverProb>
          </crossover>
          <mutation type="polynomialMutator">
            <mutationProb>0.333</mutationProb>
          </mutation>
        </reproduction>
        <fitness type="feasibleFirst">
        </fitness>
        <survivorSelection>rankNcrowdingBased</survivorSelection>
      </GAparams>

      <convergence>
        <AHDp>0.0</AHDp>
      </convergence>

      <variable name="x1">
        <distribution>unifDist</distribution>
      </variable>
      <variable name="x2">
        <distribution>unifDist</distribution>
      </variable>
      <variable name="x3">
        <distribution>unifDist</distribution>
      </variable>
      <objective>obj1, obj2</objective>
      <TargetEvaluation class="DataObjects" type="PointSet">optOut</TargetEvaluation>
      <Sampler class="Samplers" type="MonteCarlo">MC_samp</Sampler>
    </MultiObjectiveGeneticAlgorithm>
  </Optimizers>
\end{lstlisting}
"""

minimalNSGAIII = r"""
\hspace{24pt}
Multiobjective Genetic Algorithm Example (NSGA-III with the settings of Deb and Jain (2014) for three
objectives and three variables: 92 individuals for 91 reference directions, mutation probability $1/n$):
\begin{lstlisting}[style=XML]
  <Optimizers>
    <MultiObjectiveGeneticAlgorithm name="GAopt" type="NSGA-III">
      <samplerInit>
        <limit>250</limit>
        <initialSeed>42</initialSeed>
        <writeSteps>every</writeSteps>
        <type>min,min,min</type>
      </samplerInit>

      <GAparams>
        <populationSize>92</populationSize>
        <parentSelection>randomMating</parentSelection>
        <reproduction>
          <crossover type="sbxCrossover">
            <crossoverProb>1.0</crossoverProb>
            <eta>30</eta>
          </crossover>
          <mutation type="polynomialMutator">
            <mutationProb>0.333</mutationProb>
            <eta>20</eta>
          </mutation>
        </reproduction>
        <survivorSelection>rankNcrowdingBased</survivorSelection>
      </GAparams>

      <referenceDirections type="dasDennis"/>
      <objectiveNormalization type="hyperplane"/>
      <association type="perpendicular"/>
      <niching type="referencePoint"/>

      <convergence>
        <AHDp>0.01</AHDp>
      </convergence>

      <variable name="x1">
        <distribution>unifDist</distribution>
      </variable>
      <variable name="x2">
        <distribution>unifDist</distribution>
      </variable>
      <variable name="x3">
        <distribution>unifDist</distribution>
      </variable>
      <objective>obj1, obj2, obj3</objective>
      <TargetEvaluation class="DataObjects" type="PointSet">optOut</TargetEvaluation>
      <Sampler class="Samplers" type="MonteCarlo">MC_samp</Sampler>
    </MultiObjectiveGeneticAlgorithm>
  </Optimizers>
\end{lstlisting}
"""

minimalBayesianOptimizer = r"""
\hspace{24pt}
Bayesian Optimizer Example:
\begin{lstlisting}[style=XML]
  <Optimizers>
    <BayesianOptimizer name="opter">

      <objective>ans</objective>

      <variable name="x">
        <distribution>egg_dist</distribution>
      </variable>

      <variable name="y">
        <distribution>egg_dist</distribution>
      </variable>

      <TargetEvaluation class="DataObjects" type="PointSet">optOut</TargetEvaluation>

      <samplerInit>
        <limit>50</limit>
        <initialSeed>42</initialSeed>
        <writeSteps>every</writeSteps>
      </samplerInit>

      <Sampler    class="Samplers"  type="Stratified" >LHS_samp</Sampler>

      <ROM  class="Models" type="ROM">gpROM</ROM>

      <Acquisition>
        <ExpectedImprovement>
          <optimizationMethod>differentialEvolution</optimizationMethod>
          <seedingCount>30</seedingCount>
        </ExpectedImprovement>
      </Acquisition>

    </BayesianOptimizer>
  </Optimizers>
\end{lstlisting}

"""
# examples Factory
# Migration notes for inputs written before the genetic-algorithm refactor. Printed once, right after
# the Optimizers introduction, so users upgrading an existing input find it before the node reference.
gaMigrationNotes = r"""
\subsection{Upgrading genetic-algorithm inputs from earlier RAVEN versions}
\label{subsec:gaMigration}
The genetic-algorithm optimizers were reorganized. Inputs written for earlier RAVEN versions may need
the changes below. Each item states what happens to an old input that is not updated.
\begin{itemize}
  \item \textbf{Multi-objective runs use their own node.} A \xmlNode{GeneticAlgorithm} whose
    \xmlNode{objective} lists two or more variables used to run NSGA-II. It now stops at input time
    with an error. Use \xmlNode{MultiObjectiveGeneticAlgorithm} with \xmlAttr{type}\texttt{="NSGA-II"},
    and set \xmlAttr{type}\texttt{="MultiObjectiveGeneticAlgorithm"} on the \xmlNode{Optimizer} entry
    of the \xmlNode{Steps} that use it. All other sub-nodes are unchanged. The conversion script
    below does this automatically.
  \item \textbf{Selection in NSGA-II.} \xmlNode{MultiObjectiveGeneticAlgorithm} ranks individuals by
    constrained domination (Deb 2002) and crowding distance. A \xmlNode{fitness} node is still accepted
    and its value is exported, but it no longer drives selection, and a warning says so. To rank by
    a penalized scalar fitness instead, set \xmlNode{rankingAlgorithm} with
    \xmlAttr{type}\texttt{="feasibleFirstPenalty"}. NSGA-II requires
    \xmlNode{parentSelection}\texttt{tournamentSelection} and
    \xmlNode{survivorSelection}\texttt{rankNcrowdingBased}.
  \item \textbf{Single-objective runs need a fitness.} A single-objective
    \xmlNode{GeneticAlgorithm} without a \xmlNode{fitness} node under \xmlNode{GAparams} now stops with
    an error, because fitness is its selection criterion.
  \item \textbf{Default penalty weight.} When \xmlNode{b} is omitted, the constraint-penalty weight of
    \texttt{invLinear} and \texttt{feasibleFirst} is now 10 (it was 1). Constrained inputs that omit
    \xmlNode{b} therefore give different results; set \xmlNode{b}\texttt{1.0} to reproduce earlier runs.
    \xmlNode{b} accepts one value, one value per constraint (shared by every objective, as before),
    or one value per objective and constraint.
  \item \textbf{Parent selection and logistic fitness.} \texttt{rouletteWheel} now favors the fittest
    chromosome for any sign of the fitness (it used to invert the selection when every fitness was
    negative, e.g. \texttt{invLinear} on a positive objective, and failed when every fitness was zero).
    \texttt{rankSelection} now works with any objective name and gives the fittest chromosome the largest
    probability. The \xmlNode{scale} and \xmlNode{shift} of the \texttt{logistic} fitness are now
    applied; earlier versions ignored them. The \texttt{logistic} fitness now also rises as the objective
    improves for \texttt{min} objectives (earlier versions favored the larger objective even for
    \texttt{min}), and a constraint violation always lowers it. Inputs using these options give
    different results.
  \item \textbf{Reported optimum of single-objective runs.} The reported optimum is now the point with the
    highest fitness found. Earlier versions also required a lower raw objective, so in a constrained run an
    infeasible point found early, with a better objective than any feasible point, could stay the reported
    optimum for the whole run. The exported \texttt{ConstraintEvaluation\_*} values also follow their points
    from the first generation on (earlier versions could export another point's values).
  \item \textbf{Tournament selection.} The \xmlNode{kSelection} chromosomes of one tournament are now
    drawn without replacement, so a chromosome cannot compete against itself; \xmlNode{kSelection} larger
    than \xmlNode{populationSize} is an error. Results of inputs using \texttt{tournamentSelection} change.
  \item \textbf{Spread and spacing convergence.} The \xmlNode{spread} criterion is Deb's spread
    (Deb et al. 2002) of the distinct rank-1 points, with the end-point terms taken as zero, so a uniform
    front scores 0; it is defined for two objectives only. \xmlNode{spacing} is Schott's metric (L1
    nearest-neighbour distances). Both values are lower than before, so thresholds tuned for earlier
    versions stop sooner.
  \item \textbf{Without-replacement sampling, for every optimizer.} When variables share a
    \xmlNode{UniformDiscrete} distribution with the \texttt{withoutReplacement} strategy, RAVEN now checks
    at initialization that the distribution has at least as many values as variables, and stops with an
    error otherwise; duplicate values in user-provided \xmlNode{initial} points are repaired. This applies
    to every optimizer, not only the genetic algorithms.
  \item \textbf{Checkpoints.} The \xmlNode{writeCheckpoint} and \xmlNode{restartFrom} nodes of
    \xmlNode{samplerInit} are replaced by the \xmlNode{checkpoint} node of every optimizer, whose resumed
    runs equal uninterrupted runs (see the user guide section on checkpoints). Restart (\texttt{.ravenrst})
    files cannot be resumed; start such runs again. Inputs can be converted with
    \texttt{scripts/conversionScripts/toCheckpointNode.py}.
  \item \textbf{Plugin and developer code.} Code that reads optimizer internals must use the new names:
    the \texttt{info['optVal']} key and the \texttt{\_expectedOptVal} attribute are now
    \texttt{info['minObjVal']} and \texttt{\_expectedMinObjVal} in \xmlNode{GradientDescent},
    \xmlNode{SimulatedAnnealing}, \xmlNode{BayesianOptimizer}, the acquisition functions and the step
    manipulators, and the \texttt{modifyAcceptance} keyword arguments follow the same rename. In the
    genetic algorithms, \texttt{matingPopInputs} is now \texttt{population}, \texttt{bestFitness} is
    \texttt{bestFitVal}, and the population containers are \texttt{popFitVals}, \texttt{popMinObjVals}
    and \texttt{popConstraintVals}. Custom parent-selection operators receive the fitness as
    \texttt{popFitVals} (\texttt{fitness} is still accepted).
\end{itemize}
To convert existing inputs, run (from the RAVEN directory)
\begin{lstlisting}[language=bash]
python scripts/conversionScripts/toMultiObjectiveGA.py input1.xml input2.xml ...
\end{lstlisting}
It converts every multi-objective \xmlNode{GeneticAlgorithm} and its \xmlNode{Steps} references,
editing only those tags, so comments, formatting and line endings are kept (tags inside XML comments
are ignored). A byte-for-byte copy of each changed file is kept as \texttt{input.xml.bak}. It also lists
settings to review by hand: a \xmlNode{parentSelection} or \xmlNode{survivorSelection} that NSGA-II
rejects, a \xmlNode{fitness} that no longer drives selection, a constrained \texttt{invLinear} or
\texttt{feasibleFirst} fitness without \xmlNode{b}, and a single-objective \xmlNode{GeneticAlgorithm}
without \xmlNode{fitness}. A file with such a note is reported as needing a manual edit, and the exit
code is the number of files that failed or need one. With \texttt{-{}-check} it only reports, without
writing.
"""

exampleFactory = {'GradientDescent':minimalGradientDescent,'SimulatedAnnealing':minimalSimulatedAnnealing,'GeneticAlgorithm':minimalGeneticAlgorithm,'MultiObjectiveGeneticAlgorithm':minimalMultiObjectiveGeneticAlgorithm,'BayesianOptimizer':minimalBayesianOptimizer}

# Concrete multi-objective GA algorithms are registered under MultiObjectiveGeneticAlgorithm (selected
# via <MultiObjectiveGeneticAlgorithm type="...">), not as top-level optimizer factory types, so they
# are documented from MultiObjectiveGeneticAlgorithm.knownAlgorithms rather than factory.knownTypes().
# Each entry maps a registered algorithm name to its minimal XML example.
multiObjectiveExampleFactory = {'NSGA-III': minimalNSGAIII}

#------------#
# OPTIMIZERS #
#------------#
from ravenframework import Optimizers
msg = ''
# base classes first
optDescr = wrapText(Optimizers.Optimizer.userManualDescription(), '  ')
msg += optDescr
msg += gaMigrationNotes

def algorithmLatex(name, algorithmClass, baseSpecs):
  """
    Document one concrete multi-objective GA algorithm as a subsubsection of the
    MultiObjectiveGeneticAlgorithm entry: its description plus only the nodes and parameters it adds
    to the shared MultiObjectiveGeneticAlgorithm spec, so the shared options are written once.
    @ In, name, str, registered algorithm name (the value of the type attribute)
    @ In, algorithmClass, class, MultiObjectiveGeneticAlgorithm subclass implementing the algorithm
    @ In, baseSpecs, InputData.ParameterInput, the shared MultiObjectiveGeneticAlgorithm spec
    @ Out, tex, str, LaTeX for the algorithm subsubsection
  """
  specs = algorithmClass.getInputSpecification()
  baseNames = set(sub.getName() for sub in baseSpecs.subs)
  extraSubs = [sub for sub in specs.subs if sub.getName() not in baseNames]
  tex = '\n\n\\subsubsection{' + name + '}\n' + wrapText(specs.description, indent='  ') + '\n'
  if extraSubs:
    tex += '\n  In addition to the options above, \\xmlAttr{type}=\\xmlString{' + name + '} reads the following'
    tex += ' subnodes of \\xmlNode{MultiObjectiveGeneticAlgorithm}:\n  \\begin{itemize}\n'
    for sub in sorted(extraSubs, key=lambda sub: sub.printPriority):
      tex += sub.generateLatex(recDepth=2) + '\n'
    tex += '  \\end{itemize}\n'
  else:
    tex += '\n  It reads no subnodes beyond the shared options above.\n'
  return escapeUnderscore(tex)

# Document each concrete multi-objective GA algorithm (selected via <MultiObjectiveGeneticAlgorithm
# type="...">) as a subsubsection of the MultiObjectiveGeneticAlgorithm entry written above. The factory
# loop does not reach them because they are registered under MultiObjectiveGeneticAlgorithm rather than
# as top-level factory types.
multiObjectiveBase = Optimizers.factory.returnClass('MultiObjectiveGeneticAlgorithm')

# write all known types; each concrete multi-objective algorithm follows its MultiObjectiveGeneticAlgorithm entry
for name in Optimizers.factory.knownTypes():
  obj = Optimizers.factory.returnClass(name)
  specs = obj.getInputSpecification()
  tex = specs.generateLatex()
  tex = insertSolnExport(tex, obj)
  msg += tex
  msg += exampleFactory[name]
  if obj is multiObjectiveBase:
    for algorithmName, algorithmClass in multiObjectiveBase.knownAlgorithms.items():
      msg += algorithmLatex(algorithmName, algorithmClass, specs)
      if algorithmName in multiObjectiveExampleFactory:
        msg += multiObjectiveExampleFactory[algorithmName]

fName = os.path.abspath(os.path.join(os.path.dirname(__file__), 'optimizer.tex'))
with open(fName, 'w', encoding='utf-8') as f:
  f.writelines(removeTrailingWhitespace(msg))

print(f'\nSuccessfully wrote "{fName}"')
