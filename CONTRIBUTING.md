# Contributing

Thank you for helping improve **AI-Based Automated Urban Parcel Mapping and Cadastral Feature Extraction Using Drone Imagery**. This guide explains how project teammates and external contributors can make changes, push their work safely, and submit it for review.

The default branch is \`main\`. **Do not commit or push directly to \`main\`**. Every contribution should be made on its own branch and submitted through a pull request (PR).

## 1. Before you start

- Read the project README and the relevant methodology or module documentation.
- Check open issues and coordinate with the project team so two contributors do not unknowingly work on the same change.
- Keep each contribution focused. For large changes, discuss the approach with the maintainers before implementation.
- Make sure Git is installed and that you can authenticate with GitHub.

## 2. Get the repository

### A. Project teammate with write access

Clone the shared repository and create a feature branch:

~~~bash
git clone https://github.com/KishanHP1808/AI-Based-Automated-Urban-Parcel-Mapping-and-Cadastral-Feature-Extraction-Using-Drone-Imagery.git
cd AI-Based-Automated-Urban-Parcel-Mapping-and-Cadastral-Feature-Extraction-Using-Drone-Imagery

git switch main
git pull --ff-only origin main
git switch -c feature/short-description
~~~

Use a descriptive branch name, for example:

- \`feature/occlusion-review\`
- \`fix/parcel-vectorization\`
- \`docs/setup-instructions\`
- \`test/alignment-validation\`

Push your branch to the shared repository with the steps in Section 5.

### B. External contributor without write access

1. Open the repository on GitHub and select **Fork**.
2. Clone your fork. Replace \`YOUR-USERNAME\` with your GitHub username:

~~~bash
git clone https://github.com/YOUR-USERNAME/AI-Based-Automated-Urban-Parcel-Mapping-and-Cadastral-Feature-Extraction-Using-Drone-Imagery.git
cd AI-Based-Automated-Urban-Parcel-Mapping-and-Cadastral-Feature-Extraction-Using-Drone-Imagery

git remote add upstream https://github.com/KishanHP1808/AI-Based-Automated-Urban-Parcel-Mapping-and-Cadastral-Feature-Extraction-Using-Drone-Imagery.git
git fetch upstream
git switch -c feature/short-description upstream/main
~~~

3. Push your branch to your fork using \`git push -u origin feature/short-description\`.
4. Open a pull request from your fork's branch into the original repository's \`main\` branch.

## 3. Set up your development environment

Use the setup instructions in the README for the part of the project you are changing.

### Python environment

~~~bash
python -m venv .venv
~~~

Activate it:

~~~powershell
# Windows PowerShell
.venv\Scripts\Activate.ps1
~~~

~~~bash
# macOS / Linux
source .venv/bin/activate
~~~

Install Python dependencies:

~~~bash
python -m pip install -r requirements.txt
~~~

When local environment variables are needed, copy the template and edit your local copy:

~~~powershell
# Windows PowerShell
Copy-Item .env.example .env
~~~

~~~bash
# macOS / Linux
cp .env.example .env
~~~

Use local development values. Never put real API keys, passwords, private keys or service-account files into a commit.

### Frontend (only when changing the React application)

~~~bash
cd frontend
npm install
npm run build
~~~

The frontend build runs the TypeScript checks and Vite production build. Return to the repository root with \`cd ..\` when finished.

## 4. Make and test your change

- Change only the files needed for your task.
- Follow the existing structure and reuse the shared pipeline rather than creating separate, inconsistent implementations for Streamlit, FastAPI or Colab.
- For pipeline or API changes, run the relevant tests. The repository's documented test command is:

~~~bash
pytest -v backend/tests/test_pipeline_and_api.py
~~~

- For frontend changes, run \`npm run build\` from \`frontend/\`.
- Add or update tests when changing algorithms, geometry handling, API behaviour or data validation.
- In your pull request, state clearly which checks you ran and whether any could not be run.

## 5. Commit and push your branch

Review the files before committing:

~~~bash
git status
git diff
~~~

Stage only the files related to your change, then commit:

~~~bash
git add path/to/changed-file
git commit -m "docs: describe your change"
~~~

Use a short, descriptive commit prefix where appropriate:

- \`feat:\` new functionality
- \`fix:\` bug fix
- \`docs:\` documentation
- \`test:\` tests
- \`refactor:\` code restructuring without intended behaviour change

Push the feature branch (not \`main\`):

~~~bash
git push -u origin feature/short-description
~~~

For later updates to the same branch, use:

~~~bash
git add path/to/changed-file
git commit -m "fix: explain the follow-up change"
git push
~~~

## 6. Open a pull request

On GitHub, create a pull request with:

- **Base repository:** this project repository
- **Base branch:** \`main\`
- **Compare branch:** your feature branch
- **Title:** a clear summary of the change

Include in the PR description:

1. What changed and why.
2. Which issue or project task it addresses, if applicable.
3. The tests/build commands you ran and their results.
4. Screenshots or sample outputs for visible UI or map changes.
5. Any assumptions, limitations, data sources or migration steps reviewers should know.

Keep the PR focused and respond to reviewer feedback by pushing additional commits to the same branch. Do not merge your own PR unless the maintainers have explicitly assigned that responsibility.

## 7. Project-specific contribution rules

Because this project works with geospatial data and cadastral analysis, contributors must preserve the following principles:

- Treat \`ai_detected\`, \`inferred_occluded\` and \`auto_adjusted\` boundaries as advisory analytical drafts, not legally surveyed or legally binding property boundaries.
- Do not silently convert an AI-generated or inferred boundary into \`manually_verified\`. Human verification must remain an explicit review action.
- Preserve the meaning and provenance of the five boundary states: \`existing_cadastral\`, \`ai_detected\`, \`inferred_occluded\`, \`auto_adjusted\` and \`manually_verified\`.
- Report when \`classical_watershed_fallback\` is used. Do not describe fallback output as SAM output.
- Keep coordinate reference systems, units, geometry validity and alignment assumptions explicit. Do not silently assign a CRS to ungeoreferenced imagery.
- Use the repository's \`SYNTHETIC_TEST_ONLY\` data for reproducible software tests. Do not present synthetic test results as real-world accuracy validation.
- Document the source and licence of any new imagery, vector data, model weights or datasets. Do not upload private, personal or restricted cadastral data.
- Add or update tests for changes to segmentation, classification, vectorization, occlusion, alignment, error detection, exports or API contracts.

## 8. Files that must not be committed

The repository's \`.gitignore\` excludes many local and generated files. Check \`git status\` before every commit. In particular, do not commit:

- \`.env\` files containing local credentials or secrets (keep \`.env.example\` as a placeholder template).
- API keys, database passwords, private keys, Firebase/service-account credentials or tokens.
- Local uploads, generated outputs, local databases, synthetic test bundles or private geospatial datasets.
- Downloaded model checkpoints or other large generated artifacts unless a maintainer has explicitly approved the storage method.
- Virtual environments, \`node_modules/\`, caches or build output.

If a secret is accidentally committed, removing it in a later commit is not enough. Notify the maintainers immediately and rotate/revoke the exposed credential.

## 9. Need help?

For access problems, unclear tasks, large architectural changes or questions about the review process, contact the project maintainer through the repository's GitHub issues or the project team.

Thank you for contributing!
