# Machine Gnostics: Small Data, Big Impact — book labs

The lab code of the book *Machine Gnostics: Small Data, Big Impact* by Nirmal Parmar.

Machine Gnostics applies Mathematical Gnostics, the theory of uncertainty in individual data items created by Pavel Kovanic, to machine learning, deep learning and data analysis. The book builds the ideas step by step, and every chapter comes with a lab. This repository holds those labs, so you can run them yourself.

## What is here

| Folder | What it holds | Best for |
|---|---|---|
| [`notebooks/`](notebooks/README.md) | One step-by-step notebook per chapter: the lab explained in short steps, with the output the book prints. Each opens in Google Colab with one click. | Reading and running the labs, with nothing to install |
| [`examples/`](examples/README.md) | One folder per chapter: the script printed in the book (`lab.py`), the output it printed (`output.txt`), and the script that draws its figure (`plot.py`). | Running the labs on your own computer |

## Quick start

**In your browser:** open [`notebooks/README.md`](notebooks/README.md) and click **Open in Colab** next to a chapter. Run the cells from the top; the first cell installs the library.

**On your own computer** (Python 3.11 or newer):

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install machinegnostics==0.0.8 matplotlib
cd examples/ch01_when_averages_lie
python lab.py
```

The labs were checked with library version 0.0.8. With that version, your output should match `output.txt` and the book. A newer version may print slightly different numbers. Chapter 19 also needs `mlflow`, Chapter 29 needs `pyreadr`, and Chapter 33 needs `statsmodels`. The case studies of Part V (Chapters 27–34) download public data at run time, so they need an internet connection. New to Python? Chapter 4 of the book, *Your workbench*, sets everything up step by step, and `examples/ch04_your_workbench` is its first-run lab.

## The library

Machine Gnostics is open source: [github.com/MachineGnostics/machinegnostics](https://github.com/MachineGnostics/machinegnostics) and [machinegnostics.com](https://www.machinegnostics.com).

## Licence

Machine Gnostics is open-source software released under the GNU General Public License v3.0, and the code in this repository is released under the same licence (see [LICENSE](LICENSE)).

© 2026 Dr. Nirmal Parmar, PhD.
