# Publishing this repo to GitHub

**Option A: GitHub CLI**
```bash
cd information-theory-tutorial
git init -b main && git add . && git commit -m "Initial commit: information theory tutorial"
gh auth login
gh repo create information-theory-tutorial --public --source=. --push
```

**Option B: website**
1. Create an empty repo named `information-theory-tutorial` at https://github.com/new (no README/license).
2. Then:
```bash
git init -b main && git add . && git commit -m "Initial commit"
git remote add origin https://github.com/<your-username>/information-theory-tutorial.git
git push -u origin main
```

After pushing: replace `<your-username>` / `<your name>` in `README.md` and `LICENSE`, add topics
(`information-theory`, `entropy`, `python`, `tutorial`) and confirm the CI badge turns green.
