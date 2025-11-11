import threading
import os
from tugofwar import results
from tugofwar import TugOfWar
import pandas as pd
import time

if os.path.exists("tugofwar_results.csv"):
    os.remove("tugofwar_results.csv")
    print("Results reset successfully.")

# print("The game will run silently, so no output will be shown.")
n = int(input('Enter how many times you want to run the game: '))

# dt = float(input('Enter round length in seconds (default 1): ') or 1)
dt = 1 

def run_game(file_lock, k, dt):
    game = TugOfWar(file_lock=file_lock, gno = k, rlen=dt)
    game.run()
    game.save_results()

file_lock = threading.Lock()

start_time = time.time()
threads = []
for i in range(max(1,n)):
    t = threading.Thread(target=run_game, args=(file_lock, i+1, dt))
    t.start()
    threads.append(t)

for t in threads:
    t.join()

elapsed = time.time() - start_time
print(f"All {n} games completed in {elapsed:.2f} seconds.")
results_df = pd.DataFrame(results)
if not results_df.empty:
    results_df.to_csv("tugofwar_results.csv", index=False)
    print(f"Results saved to tugofwar_results.csv ({len(results_df)} rows)")
else:
    print("No results to save.")

import plotting
plotting.run(dt)