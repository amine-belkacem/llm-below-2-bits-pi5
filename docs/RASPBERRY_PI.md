# Running on the Raspberry Pi 5

My board: Raspberry Pi 5, 16 GB, Kali Linux arm64, official 27 W supply, active cooler.
Everything below runs on the Pi over SSH. Kali's default shell is zsh, so scripts are
always started with `bash` explicitly.

## 1. Once

```bash
git clone https://github.com/amine-belkacem/llm-below-2-bits-pi5
cd llm-below-2-bits-pi5
bash bench/pi_setup.sh
```

This builds llama.cpp at the tag in `LLAMA_CPP_VERSION` into `~/llama.cpp/build/bin` and
creates `.venv` with the pinned Python packages. Models go to `~/models` (about 3 GB for
J1, 40 GB for the whole study), never into the repo.

## 2. Before every measurement campaign

```bash
sudo systemctl isolate multi-user.target   # stop the desktop (back: graphical.target)
echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
```

Both settings are lost at reboot, and `bench/bench_model.sh` logs them next to every
number, so a run made with the desktop up or the `ondemand` governor can be spotted.

## 3. J1

```bash
bash bench/run_j1.sh 2>&1 | tee results/j1_pi.log
```

In order: item sets and calibration text rebuilt and compared with the committed hashes,
download and conversion of Qwen3-1.7B, Q8_0 + importance matrix + IQ2_XXS + IQ1_S,
speed and peak memory of each, the full evaluation of each, then the C1 re-run and the
position-bias run. If anything stops it (power cut, SSH drop), the same command resumes.
Running it inside `tmux` avoids losing it when the SSH session closes.

Then send me back (or push) `results/`: `raw/`, `bench/`, `models/`, `repeat/` and the log.
