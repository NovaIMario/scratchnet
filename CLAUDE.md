# Scratchnet: notes for Claude

A convolutional neural network written from scratch in NumPy, with a page where you draw digits. Live: https://novaimario.github.io/scratchnet/

## Commands
| Do | Command |
|---|---|
| install | `pip install -r requirements.txt` |
| test the gradients | `python -m pytest -q` |
| train, writes `web/model.json` | `python train.py` |
| run the page | `cd web && python -m http.server 8000` |

## Where to start reading
- `scratchnet/`: the network. `train.py`: training. `web/`: the page.

## Going live
Push to `main`: GitHub Actions runs the tests, then publishes the site to GitHub Pages. Only `web/` is published.

## Watch out
- On this kind of Windows PC set `OPENBLAS_NUM_THREADS=1` before training, or NumPy is very slow.
- The page must prepare a drawing exactly as MNIST does (README, "Matching MNIST in the browser").
- Keep the numbers in `README.md` true: measure again when you change what they describe.
- Never commit keys, passwords or `.env` files.
