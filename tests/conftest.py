import os
import sys

# Permite "import futbol" al ejecutar pytest desde la raíz del repositorio.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
