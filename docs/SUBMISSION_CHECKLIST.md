# Phase 2 submission checklist (deadline: 22 December, 10:59 PM)

Only **one** group member submits on Teams. Items marked **YOU** cannot be done by the code: they need your
own GitHub, Kaggle and Zenodo accounts.

| # | Required item | Status | What to do |
|---|---------------|--------|------------|
| 1 | Project proposal document | Ready | `docs/Group29_Steel_Defect_Proposal_Phase2.docx`. Read it once, check names and date, export a PDF if Teams asks for one. |
| 2 | CNN implementation (working Python code) | Ready | `steeldefect/` and `scripts/`. Tested with `pytest -q`. |
| 3 | Transfer learning comparison | **YOU: run once** | Run the Kaggle notebook (about 40 min on GPU). It trains ResNet-18 with ImageNet weights, which the build environment could not download. Then `outputs/` contains the real comparison (the folder `outputs_reduced_cpu/` is the small CPU verification run and stays as it is). |
| 4 | Public GitHub repository | **YOU** | See "GitHub" below. |
| 5 | Kaggle notebook link | **YOU** | See "Kaggle" below. |
| 6 | Zenodo DOI | **YOU** | See "Zenodo" below. |
| 7 | README file | Ready | `README.md`. Replace the three placeholders (GitHub link, Kaggle link, DOI). |
| 8 | Other GitHub files | Ready | `LICENSE`, `requirements.txt`, `CITATION.cff`, `.zenodo.json`, `.gitignore`, `tests/`, `docs/`, `outputs/`. |
| 9 | Frontend | Ready | `app/streamlit_app.py`, run with `streamlit run app/streamlit_app.py`. |

## 1. Kaggle (run the experiments)

1. kaggle.com > Create > New Notebook > File > Import Notebook > upload `notebooks/kaggle_run_all.ipynb`.
2. Settings: Accelerator **GPU**, Internet **On**. Add Input: dataset **NEU surface defect database**.
3. Put your GitHub user name in the first code cell (after step 2 below), then **Run All**.
4. When finished, download `outputs_for_github.zip` from the Output tab and unzip it into the repo's `outputs/` folder
   (replace the pilot files that are already there). Keep `outputs_reduced_cpu/` unchanged.
5. Click **Share** > make the notebook **Public**, copy the link.

## 2. GitHub (public repository)

```bash
cd steel-surface-defect-illumination
git init
git add .
git commit -m "Phase 2: CNN, transfer learning, lighting simulation, Streamlit app"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/steel-surface-defect-illumination.git
git push -u origin main
```

Create the empty public repository on github.com first (no README, no licence, so the push is clean).
Then search the repository for `YOUR-USERNAME` and replace it (README, `CITATION.cff`, `.zenodo.json`, notebook).

## 3. Zenodo (DOI for the repository)

1. zenodo.org > log in with GitHub > profile menu > **GitHub** > switch **ON** for your repository.
2. On GitHub: **Releases > Draft a new release**, tag `v1.0.0`, title "Phase 2 submission", publish.
3. Zenodo archives the release automatically and issues a DOI (**Zenodo > Upload > your record**).
   Use the **concept DOI** (always points to the latest version) or the version DOI.
4. Put the DOI into `README.md` (badge line), `CITATION.cff` (`doi:`), commit and push.
   The DOI is valid for the first release, so you do not need to publish a second release for this edit.

Create the release **after** the Kaggle outputs are in the repository, so the archived version includes them.

## 4. Final check before submitting on Teams

- [ ] `pytest -q` passes.
- [ ] `app/samples/` holds six images from the dataset. Check the dataset terms; delete the folder if you prefer not to publish any image.
- [ ] `outputs/figures/` contains accuracy and loss curves, confusion matrices, bar charts; `outputs/reports/` contains classification reports.
- [ ] README links open (GitHub, Kaggle, Zenodo DOI).
- [ ] Repository is **public** (open the link in a private browser window).
- [ ] Proposal document is up to date and the Teams submission lists: proposal, GitHub link, Kaggle link, Zenodo DOI.
