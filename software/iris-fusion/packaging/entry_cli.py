import multiprocessing
import sys

from iris_cli.main import main

if __name__ == "__main__":
    multiprocessing.freeze_support()  # the frozen iris-cli.exe starts worker processes (IRIS-037 P1.2)
    sys.exit(main())
