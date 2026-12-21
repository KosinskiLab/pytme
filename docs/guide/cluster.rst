Cluster execution
=================

``pytme batch`` runs ``match``, ``pick`` or ``refine`` on multiple
input files. For example, this submits one ``match`` job per tomogram
on the EMBL cluster.

.. code-block:: bash

   pytme batch match \
       --targets 'project/tomograms/rec_*_bin4.mrc' \
       --tilt-files 'project/metadata/*.xml' \
       --submit-command 'sbatch' \
       --submit-args '--cpus-per-task=4 --mem=32G --time=05:00:00
         --gres=gpu:1 --partition=gpu-el10 --qos=normal' \
       -- \
       --template project/templates/template.mrc -a 7

Options before ``--`` configure input discovery and job submission. Options
after ``--`` are passed to the corresponding tool, here ``pytme match``.


How batch works
---------------

Input discovery uses quoted glob patterns. The ``*`` matches the variable
part of a filename, and files pair when that part is the same.

.. code-block:: text

   --targets 'tomograms/rec_*_bin4.mrc'     rec_TS_037_bin4.mrc  ->  TS_037
   --tilt-files 'metadata/*.xml'            TS_037.xml           ->  TS_037

Both patterns capture ``TS_037``, so ``TS_037.xml`` is passed to the job
that matches ``rec_TS_037_bin4.mrc``.

Use **only one** ``*`` per pattern, in the filename only. A pattern without
``*`` supplies one shared file to all jobs. Each supplied metadata or mask
pattern must match a file for every selected tomogram. For separate angle
and defocus files, pass one pattern per kind of file, such as
``--tilt-files 'project/tilts/*.tlt' 'project/ctf/*_CTF.txt'``.

To process a subset, pass ``--datasets`` a file listing the captured keys,
such as ``TS_037``, one per line.


Job submission
--------------

``--submit-command`` chooses the submission command. By default, batch uses
the first of ``sbatch``, ``qsub`` and ``bsub`` found on ``PATH``. For another
scheduler, change both this command and its arguments. If none is found,
jobs run sequentially on the current machine; ``--submit-command bash``
explicitly selects local execution.

``--submit-args`` passes options to that command. Replace the resources,
partition and QoS in the example with your cluster's settings. Without this
option, the scheduler's defaults apply.

By default each dataset is its own job. ``--jobs N`` spreads the datasets
over ``N`` jobs, and each job runs its datasets one after another in a single
process. The start-up cost is then paid once per job. Set ``N`` to the number
of jobs you want to run at the same time, for example the number of GPUs.

.. versionadded:: 1.0.1


Run pick jobs
-------------

.. code-block:: bash

   pytme batch pick \
       --input-files 'match/*.hdf5' \
       -- \
       --exclusion-radius 150 \
       --n-false-positives 10 \
       --edge-distance 150 \
       --output-format relion4

Several quoted patterns can be passed to ``--input-files`` or
``--background-files``, analogous to ``--tilt-files`` above.


Run refine jobs
---------------

.. code-block:: bash

   pytme batch refine \
       --targets 'project/tomograms/rec_*_bin4.mrc' \
       --tilt-files 'project/metadata/*.xml' \
       --poses 'pick/rec_*_bin4.star' \
       -- \
       --template project/templates/template.mrc \
       --search-radius 30

Refinement takes each target together with the poses pick wrote for it,
so ``--poses`` is a side pattern that pairs on the key the target
pattern captures.


Troubleshooting
---------------

Jobs use the Python executable that runs batch. If a job is missing required
environment settings, for example after using SLURM's ``--export=NONE``, add
``--environment-setup`` before ``--`` to repeat the necessary setup in each
job, such as ``--environment-setup 'module load pyTME'``. Use the same
software environment as for batch itself.

Use ``--dry-run --script-dir batch_scripts`` before ``--`` to write job
scripts without submitting them. This lets you inspect the generated
commands when troubleshooting. If compute nodes cannot access the default
temporary script directory, use ``--script-dir`` to choose a shared location.

To set job names and log paths, ``--submit-args`` supports the placeholders
``{job_name}``, ``{output_file}`` and ``{error_file}``. For SLURM, for example,
add ``--job-name={job_name} --output={output_file} --error={error_file}``.
