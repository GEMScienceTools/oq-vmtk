Installation
############

OQ-VMTK supports **Python 3.11, 3.12 and 3.13** on Linux, Windows and macOS
(Apple Silicon). You will also need `Git <https://git-scm.com/downloads>`_.
Install OQ-VMTK inside a **virtual environment**: an isolated Python
environment that keeps the pinned dependencies of this project (shared with the
OpenQuake Engine) separate from your system's Python installation and from
other projects, avoiding version conflicts.

Clone the Repository
--------------------

Open a terminal in the folder where you want to keep the code, then run:

.. code-block:: bash

   git clone https://github.com/GEMScienceTools/oq-vmtk.git
   cd oq-vmtk

All the following commands are run from inside this ``oq-vmtk`` folder.

Create and Activate a Virtual Environment
-----------------------------------------

This creates a virtual environment folder inside the repository and activates
it. In the commands below, ``.venv`` is the name of that folder: replace it with
any name you like (e.g. ``vmtk``), and use the same name in both the create and
activate commands.

**Linux / macOS:**

.. code-block:: bash

   python3 -m venv .venv
   source .venv/bin/activate

**Windows (Command Prompt):**

.. code-block:: bat

   python -m venv .venv
   .venv\Scripts\activate

In Windows PowerShell, activate with ``.venv\Scripts\Activate.ps1`` instead.

Once activated, your prompt starts with the environment name in brackets, e.g.
``(.venv)``. To leave the environment later, run ``deactivate``.

.. image:: ../../imgs/install-venv.svg
   :alt: Terminal session: creating and activating a virtual environment with python3 -m venv .venv and source .venv/bin/activate
   :width: 100%

Install Dependencies
--------------------

With the virtual environment active, check your Python version:

.. code-block:: bash

   python --version

Then install the requirements file that matches your Python version and
operating system. Files are named ``requirements-py<MAJOR><MINOR>-<os>.txt``;
for example, with Python 3.12:

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Operating system
     - Command
   * - Linux
     - ``pip install -r requirements-py312-linux.txt --timeout=100``
   * - Windows
     - ``pip install -r requirements-py312-win64.txt --timeout=100``
   * - macOS (Apple Silicon)
     - ``pip install -r requirements-py312-macos_arm64.txt --timeout=100``

For Python 3.11 or 3.13, replace ``py312`` with ``py311`` or ``py313``.

The ``--timeout=100`` option prevents slow downloads of the larger packages
from failing. To avoid typing it every time, set it once globally:

.. code-block:: bash

   pip config set global.timeout 100

.. image:: ../../imgs/install-requirements.svg
   :alt: Terminal session: installing the pinned dependencies with pip install -r requirements-py312-linux.txt
   :width: 100%

Install OQ-VMTK
---------------

**Standard install (recommended):**

.. code-block:: bash

   pip install .

**Editable install** (for contributors who modify the source code):

.. code-block:: bash

   pip install -e .

Verify the Installation
-----------------------

.. code-block:: bash

   python -c "import openquake.vmtk; print(openquake.vmtk.__version__)"

This should print the installed version, e.g. ``1.2.0``.

.. image:: ../../imgs/install-package.svg
   :alt: Terminal session: installing OQ-VMTK with pip install . and printing version 1.2.0
   :width: 100%

All releases are archived on Zenodo under the concept DOI
`10.5281/zenodo.17524871 <https://doi.org/10.5281/zenodo.17524871>`_, which
always resolves to the latest version.
