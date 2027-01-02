from Trainer import save_path
from modules.evo_alg.mapElites import load_alg
import os

if os.path.isfile(save_path):
    alg, _, _ = load_alg(save_path)
    alg.finish()
else:
    print('Archive Not Found')