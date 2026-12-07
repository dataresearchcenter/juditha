## v4.10.0 (2026-12-08)

### Feat

- **ci**: switch to commitizen, release workflow
- **docs**: update benchmarks
- **extract**: use trie from shingles

### Fix

- **docker**: add git temporarily

## v4.9.0 (2026-12-05)

### Feat

- **deps**: add http,s3,putfs backend extras
- **cli,rpc**: serve automaton only
- move normalization, tokenization into shingles upstream lib
- update benchmarks

## v4.8.1 (2026-11-20)

### Feat

- **cli**: add automation build, speed up via module level Settings()

## v4.8.0 (2026-11-15)

### Feat

- **grpc**: run batch lookups in threads
- add batch search to tantivy lookups

### Fix

- **tantivy**: also match on name keys

## v4.7.0 (2026-11-03)

### Feat

- fix data via opensanctions/datapatch
- inline dataresearchcenter/geonames-tagger
- add entity topics

### Fix

- **geonames**: tame results via original wordfreq approach
- **tests**: add missing files

## v4.6.1 (2026-10-30)

## v4.6.0 (2026-08-24)

### Feat

- add grcpio endpoint
- adapt to upcoming ftmq Query
- use msm from newer tantivy

## v4.4.0 (2026-05-17)

### Feat

- Add documentation
- Percolator

### Refactor

- Refactor aggregator, add extractor

### Perf

- Performance optimizations via lru_cache

## v4.3.0 (2026-02-02)

### Fix

- **store**: Properly recreate index after destroy

### Refactor

- Use leveldb instead of duckdb for aggregator
- **predict**: Don't generate tokens

### Perf

- **validate**: Save & load tokens line based
- **validator**: Simplify file format

## v4.2.2 (2025-10-08)

## v4.2.1 (2025-09-01)

### Fix

- **validate**: Don't fail so loud

## v4.2.0 (2025-08-31)

### Feat

- **store**: Add schema filter to lookup
- Add schema prediction via fasttext
- **store**: Add aliases and countries as extra field

### Refactor

- **predict**: Refactor sample generation

## v4.1.0 (2025-08-13)

### Feat

- Add poor mans name validator
- Add symbols

### Fix

- **io**: Fix load names schemata

### Perf

- **store/search**: First look for caption only

## v4.0.1 (2025-07-21)

### Fix

- **aggregator**: Don't forget the last one

## v4.0.0 (2025-07-21)

### Fix

- lol

### Refactor

- Do better name aggregation

### Perf

- Rewrite aggregation and use multiple schemata

## v0.1.2 (2025-06-16)

## v0.1.1 (2025-06-06)

## v0.1.0 (2025-06-05)

### BREAKING CHANGE

- ♻️ Use tantivy and refactor to simplify this thing

### Feat

- fuzzy scan small text for known names

### Perf

- **scan**: iterate better through text chunks

## v0.0.4 (2024-01-04)

### Feat

- add schema classifier

### Fix

- **cache**: only index schema if valid name
- **clean**: ensure string
- ensure tokens
- ensure values

## v0.0.3 (2023-10-11)

### Feat

- **api**: add fuzzy lookup
- **store**: add fuzzy lookup

## v0.0.2 (2023-10-11)

### Feat

- **sources**: use juditha as a source for juditha
- more io
