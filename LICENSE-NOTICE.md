# Repository boundary

This analysis repository **imports** existing modules from JDP-Image-Selection at runtime; it does not vendor, copy, or modify those source files. The original repository's licence and third-party licences still apply to those imported dependencies.

Do not commit proprietary images, company model weights, trained PCA parameters, derived features, run outputs, or configuration containing secrets. `.gitignore` excludes common generated paths and model formats; review `git status` before every push.
