# third_party/

Upstream code pinned as git submodules. Never copy files out of here into the package;
patch in `sepsis_mpc/` instead so the upstream commit stays identifiable for the poster's
reproducibility note.

To add (owner of each workstream adds theirs):

```bash
git submodule add <EHR2Path repo URL>     third_party/EHR2Path
git submodule add <SepsisAgent repo URL>  third_party/SepsisAgent
git submodule add https://github.com/MIT-LCP/mimic-code.git third_party/mimic-code
```
