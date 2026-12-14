# python blob_push.py RUN_DIR: upload every file of the run directory.
import sys

import blob

blob.push(sys.argv[1])
