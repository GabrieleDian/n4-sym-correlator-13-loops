#!/bin/bash
# Activate the project environment on Maxwell (login or compute node).
# Usage: source jobs/maxwell/activate_module.sh
source /etc/profile.d/modules.sh
module load maxwell conda/3.9
# absolute path: the module's PATH prepend is unreliable in non-interactive shells
. /software/mamba/2022.06/bin/mamba-init
mamba activate bootstrap-rules
