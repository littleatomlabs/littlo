# Gate files and run records for the FATURA2 results

These are the gate records behind the base-swap rows in `RESULTS-FATURA2.md` and the granite and phi-4 model cards:
for each new base, the dev gate's computation (`e21d-*`, `E22-D-*`), its verdict (`gate-*`), and the one-pass test
gate (`e21t-*`, `e22t-*`). `../verdict-E19-G1.json` is the E19-G1 verdict, shipped the same way.

**Public copies.** Each file is our gate record with private infrastructure strings replaced and every other byte
unchanged: private bucket name → `<private-bucket>`; cloud instance ID → `<instance-id>`; local project path → `<project>`; GPU host home → `<host-home>`. The `evidence` paths in the verdict files name the computation file
next to them in this folder. `original sha256` is the hash of the unredacted record we keep; `public sha256` is the
hash of the file here.

| file | what | original sha256 | public sha256 | replaced |
|---|---|---|---|---|
| `e21d-granite.json` | E21-D (dev) gate computation, base granite-4.2-8b | `927e33bcaf11753cd10daec2e6cb5150a59d70a6c972243df6c2f7d1c8f299fc` | `d0ab3ca5c57f73094556e929c9328c79b6adf37a1534df0fa5b90dcd7c4965a4` | bucket 3, instance_id 4, host_home 3 |
| `gate-e21d-granite.json` | E21-D verdict, granite: PASS, stack_d = seed 44 | `549f973910e15af465c48701979cf8070839df9205875565425bf84c7e5e2e64` | `ce60f368c79388fd60adef891563956a17a61e7dad7ae784d9b4c52dbc237a4a` | bucket 4, laptop_project_path 1, host_home 1 |
| `e21t-granite.json` | E21-T (test) gate, granite: PASS | `3533caeb58fcba4c44f5272f3d5121bb7c21cb6658a2ae1b02321e8b27560c43` | `cdca8f05974d43b13c63a5cdf3f16bbf98436cd73606dc1c3df46522486d4425` | instance_id 2 |
| `e21d-olmo.json` | E21-D gate computation, base Olmo-3-7B-Instruct | `6dc4a6f3becaff37366f8309fc18a7e78a55f757c15ccd039f60f2687fafc6a5` | `9d58ae6c0be36abbc0bb6971180a40c272f51cf68b5508d95a5eb4afb116a190` | bucket 3, instance_id 4, host_home 3 |
| `gate-e21d-olmo.json` | E21-D verdict, olmo: PASS, stack_d = seed 42 | `5c55298941927eadb3ddaf266bf9edafec9d4baf9cadbbc614a3795a039a6993` | `ab8e1bd632100d657e1a40dc56238becf94d95cc94b522a0f54fca52deacdef1` | bucket 4, laptop_project_path 1, host_home 1 |
| `e21t-olmo.json` | E21-T gate, olmo: FAIL | `236ae3439a95281ea72c175a6f98ef2cb9cba35aa37c0a0ba94c086cb688b07c` | `8a7e90dd92beec68d87752283cab4ca212542dd21a3d5679a0a269deb61efb90` | instance_id 2 |
| `e21d-b.json` | E21-D gate computation, base Gemma-4-12B-it (key `b`) | `60719dd311081c5d0f01880d13bc3842b266287f03ae7f870621f53bb603fafb` | `c31284e2da376a45532e0eefcf0cba3f90ae57864326bfc0861253c55ed38956` | bucket 3, instance_id 4, host_home 3 |
| `gate-e21d-b.json` | E21-D verdict, Gemma: FAIL (S1), no test pass | `f006727b5fa75ac30268db68e6b2261c0407f037d3e0489f81187e60d46fc1d1` | `0527c8305ccc265b2244b1f08a7f83c5b11ffecc087f17d20b3eb620f73e562a` | bucket 4, laptop_project_path 1, host_home 1 |
| `E22-D-phi4.json` | E22-D (dev) gate computation, base phi-4 | `dd844e66288ecc7264030aee732feabc6934f7d6d093da6c56bb3659108de6cc` | `dd844e66288ecc7264030aee732feabc6934f7d6d093da6c56bb3659108de6cc` | none (byte-identical) |
| `gate-E22-D-phi4.json` | E22-D verdict, phi-4: PASS, stack_d = seed 43 | `a33444dfb6b99a826f28f03ed94d9b2fea431aa7e1092f71c3acd88947bf0170` | `831c5b88f260edf3bedd6ac3a6c1f3144ab4f8cc4f4fadf75e5e4e47721657e5` | bucket 4, laptop_project_path 1, host_home 1 |
| `e22t-phi4.json` | E22-T (test) gate, phi-4: PASS | `fa5b3712a217a529e99187c452661163d27709653025b8e123a3d1a8f50c7ae6` | `b1db5e149a0411f7ff913b8c2d8fe688ef149ba24b4c147489b3c80ea683e46e` | bucket 1, host_home 1 |
| `gate-e44-select.json` | E44 selection on dev: 3-shot arm | `593e261876afb1581cc71645b3affb285e7a7a3d28ffa1dc1484093a03e0312b` | `593e261876afb1581cc71645b3affb285e7a7a3d28ffa1dc1484093a03e0312b` | none |
| `E22-A1-granite.json` | E22-A1 (dev) gate, granite, five seeds, dev only: PASS | `d416cb9f121bd4e4be7f4f163bc32c1358bb27ef4c5a3940bc8150c41cf13224` | `d416cb9f121bd4e4be7f4f163bc32c1358bb27ef4c5a3940bc8150c41cf13224` | nothing |

## Other records in this folder

Built from our run outputs, keeping aggregates only (no document IDs, no model outputs, no infrastructure strings).
Only the dev split was read to build the dev checks.

| file | what | sha256 |
|---|---|---|
| `a-v1-f-devcheck.json` | Dev identity check before A-v1-f's test pass: the adapter on the test host re-run on dev, 1,397 of 1,400 raw outputs byte-identical to the seed-44 dev run, F1 0.985316 vs 0.985396; PASS | `726c28afca0f98f09f3c6c174774c7e41c6de91029ab899b06bc64dc40612259` |
| `e21t-granite-devcheck.json` | The same check for granite-stack-d: 1,400 of 1,400, F1 0.999921 = the seed-44 dev run; PASS | `9e07d4b157d7556671cbde0ebf3cd9a72e7aa1c9007d087730916a75932d60f5` |
| `e22t-phi4-devcheck.json` | The same check for e22-phi4-stack-d: 1,393 of 1,400, F1 0.984046 = the seed-43 dev run; PASS | `46b91111876d430a920473a1ff3e29d5d6a204d86c496e5aff230e74044f82c9` |
| `e22t-phi4-attempts.json` | phi-4's three test attempts: 1 stopped before any test document was read (no test-guard receipt on the host), 2 refused at start, 3 the one pass that read test documents | `acbe63498e5c59eba1c827d63086ac3c543cf676c0aa6cf27626f423acb60fdc` |
| `a-v1-f-train_summary.json` | A-v1-f's training record (seed 44; `train_wall_s` 10,814.6), unchanged | `b16457b79524da9ba4bfad52cf42a8174c389c24259b520b8cb4deab6b4ffbcd` |
| `granite-stack-d-train_summary.json` | granite-stack-d's training record (seed 44; `train_wall_s` 12,255.8), unchanged; same hash as in `../CHECKSUMS-granite-stack-s44.txt` | `45bc7420581f8c94b2cb35412994d1dacb2c36a7e7ff03a75dd1fbe8fc90dd90` |
| `phi4-stack-d-train_summary.json` | e22-phi4-stack-d's training record (seed 43; `train_wall_s` 9,833.6), unchanged; same hash as in `../CHECKSUMS-phi4-stack-s43.txt` | `61987844ef0abbb3e852da874b9131a6d620b245f9827ffe36270f4350b01845` |

The dev-check bar is the one fixed before each test pass: at least 1,390 of 1,400 raw outputs byte-identical and
|F1 check − F1 reference| ≤ 0.002. Each reference F1 reproduces its dev run manifest exactly.

Base keys: `granite` = ibm-granite/granite-4.2-8b, `olmo` = Olmo-3-7B-Instruct, `b` = Gemma-4-12B-it, `phi4` =
microsoft/phi-4; `a` / A = A-v1-f's base, Qwen/Qwen3.5-9B. Gate names (S1, S2, S2-test, S3, S4, S4g) are defined in
`RESULTS-FATURA2.md` and in the pre-registrations under `prereg/`.
