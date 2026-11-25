# License Review and Academic Integrity Policy

## 1. Distinction Between Access Modes and Legal Rights

LearnAIWithTung strictly distinguishes the following legal concepts:

1. **Free to read online**: A textbook PDF or draft hosted publicly on an author's website (such as *MML*, *Szeliski 2nd Ed. draft*, or *SLP3 draft*) is free for personal reading, **not** public domain and **not** licensed for redistribution or translation.
2. **Open access with non-commercial restriction**: Some companion slides or datasets may be used for non-profit teaching with citation, while the underlying book remains All Rights Reserved.
3. **Creative Commons ShareAlike (CC BY-SA 4.0)**: *Dive into Deep Learning* text permits adaptation if released under the same CC BY-SA 4.0 license. To keep LearnAIWithTung's own original Vietnamese prose cleanly licensed under **CC BY 4.0**, we **do not** translate or copy D2L paragraphs; instead, we write 100% original Vietnamese explanations from first principles and cite `d2l` as an external reference.
4. **Permissive open-source code licenses (MIT / BSD-3-Clause / Apache-2.0)**: Library APIs (`scikit-learn`, `PyTorch`, `NumPy`, `OpenCV`, `XGBoost`, `LightGBM`, `CatBoost`) and official code patterns are verified against installed package versions. All example scripts in `examples/` are written from scratch for this project under MIT License.
5. **Public domain / Synthetic datasets**: All runnable examples use built-in scikit-learn datasets (`load_iris`, `load_wine`, `load_breast_cancer`, `load_digits`) or deterministic synthetic generators (`np.random.default_rng`, `make_classification`, `make_regression`, `make_blobs`, `make_moons`, `make_circles`) so there are zero dataset redistribution issues and zero network dependencies during learning.

## 2. Independent Authoring Workflow

Every lesson in LearnAIWithTung follows this authoring guarantee:
- Consult the verified canonical sources in `SOURCE_REGISTRY.md` to confirm definitions, notation, and mathematical assumptions.
- Write original Vietnamese explanations tailored to 3rd-year IT students.
- Construct new numerical hand-worked examples and verify every arithmetic step via Python.
- Author original SVG diagrams in `public/diagrams/` and original interactive playgrounds in `src/visualizations/`.
- Write clean, self-contained Python examples (`examples/`) and notebooks (`notebooks/`) executed in `.venv`.
- Cite primary and supplementary sources explicitly at the bottom of every lesson without claiming official endorsement or translation status.
