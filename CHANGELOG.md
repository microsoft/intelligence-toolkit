# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

### Unreleased Template
```md
## [Unreleased]
### Added
### Changed
### Deprecated
### Removed
### Fixed
### Security
```

## [Unreleased]
### Added
- `itk-query` workspace package (`packages/itk-query`, import name `itk_query`): a v2 rewrite of Query Text Data as standalone steps over typed records, with parity tests against the v1 characterization goldens. It keeps adjacent-chunk search within one source, drops citations to unknown chunks, is independent of `PYTHONHASHSEED`, and handles empty or concept-less corpora. The app still uses v1; v2 is bundled in the wheel alongside `itk_core` and `itk_match`.
- `itk-entities` workspace package (`packages/itk-entities`, import name `itk_entities`): Build Entity Dataset restructured from one class of about 4,000 lines into stage modules of plain functions over an explicit `Session`, running on `itk-schemify`. `BuildEntityDataset` keeps the same public methods and signatures and now accepts `runs_dir`. Parity tests run the original class and the package through the same operations and compare every result. The app still uses `intelligence_toolkit.build_entity_dataset`, which is untouched.
- `itk-schemify` workspace package (`packages/itk-schemify`, import name `itk_schemify`): a standalone copy of `intelligence_toolkit.schemify`, the engine behind Build Entity Dataset, whose only toolkit dependency is `itk-core`: model requests go through `itk_core.client.OpenAIClient`, so they share its retry policy and fail with `LLMError`, and `Schemify(config, ai_configuration=...)` accepts an `OpenAIConfiguration`. Unlike the original module, the package stops a run once `max_budget` is spent, sends near-miss entity names to the model for duplicate checking, sends prompts with literal braces as written, and does not retry a completion that would re-read the same cached page. The app and `intelligence_toolkit.build_entity_dataset` still use the original module, which is untouched; the package is bundled in the wheel alongside the other `itk_*` packages.
- `OpenAIClient.generate_response` and `generate_response_async` in `itk_core`: send a Responses API request under the shared retry policy and return the SDK response.
- `itk_core.usage`: register a callback with `add_usage_callback` or `usage_callback` to receive an `LLMUsage` record (operation, model, input, output and total tokens) after every successful chat or embedding call made through `OpenAIClient`, including calls made inside workflows. A count the provider does not report is `None`. While a callback is registered, streamed chat calls send `stream_options={"include_usage": True}`; requests are unchanged otherwise.

### Changed
- Extracted the shared AI core (`intelligence_toolkit.AI`, `helpers.decorators`, `helpers.progress_batch_callback`) into the `itk-core` workspace package (`packages/itk-core`, import name `itk_core`), which is bundled in the `intelligence-toolkit` wheel rather than published separately. Imports changed to `itk_core`, `itk_core.retry` and `itk_core.progress`; there are no compatibility shims.
- `itk-core`, `itk-match`, `itk-networks` and `itk-query` now allow Python 3.13 and 3.14 (`requires-python = ">=3.11,<3.15"`), so pip can install them from a checkout on those versions. The `intelligence-toolkit` app and the other packages still require Python below 3.13.
- `itk-networks` requires `polars<2`: polars 2 removes the `columns` argument of `DataFrame.pivot` that entity record grouping uses.

### Removed
- `VECTOR_STORE_MAX_RETRIES` and `VECTOR_STORE_MAX_RETRIES_WAIT_TIME` from `helpers.constants`.
- Duplicate `app/util/df_functions.py` and `app/util/wkhtmltopdf.py`; the app now uses `intelligence_toolkit.helpers`. `quantize_datetime` and `quantize_numeric` moved to `helpers.df_functions`.

### Fixed
- Anonymize Case Data no longer imports from the Streamlit `app` package, so it works when installed from PyPI.
- Date quantization no longer uses bare `except:` blocks, which also swallowed `KeyboardInterrupt` and unrelated errors.
- Query Text Data, Extract Record Data and Generate Mock Data now read the AI settings on every page run instead of once at import, so changes saved on the Settings page apply without restarting the app.

## [0.2.0] - 2026-10-14

### Added
- Added the Build Entity Dataset workflow, powered by the vendored schemify engine: AI-driven entity discovery and research, taxonomies, dedup/merge/scope audits, safety scan, and exportable dashboard and release packages
- Added typed `LLMError` and `EmbeddingError` exceptions for AI failures

### Changed
- Changed the default LLM model to `gpt-5.4-mini`
- Added `rapidfuzz` as a dependency
- Updated LanceDB to 0.14.0, as 0.12.0 is no longer available on package indexes

### Fixed
- Fixed async AI calls never retrying; retries now honor `Retry-After` and only apply to transient errors, with SDK retries disabled to avoid multiplied retries
- Fixed streaming without callbacks and on empty-choice chunks
- Fixed `reasoning_effort` defaults for o-series models
- Fixed async OpenAI client and semaphores being reused across event loops
- Fixed sibling tasks not being cancelled when a batch fails, and progress not resetting between runs
- Fixed token counting of plain strings and replaced character-based truncation with token-accurate truncation
- Fixed vector store column search to use parameters and validated column names, and fixed `drop_table`
- Fixed Extract Record Data schema JSON download being wrapped in an extra list due to a stray trailing comma

## [0.1.3] - 2024-11-07

### Added
- Added automatic schema normalization for imported schemas to ensure OpenAI structured outputs compatibility
- Added unit tests for detect entity networks prepare_model functionality
- Added Docker validation to CI workflow
- Added comprehensive test suite for `build_network_from_entities` with coverage for trimmed attributes, integrated flags, and inferred links

### Changed
- Migrated build system from hatchling to setuptools for better package management
- Updated import paths to use `intelligence_toolkit.AI.metaprompts` instead of `app.workflows.security.metaprompts`
- Added unit tests for coverage
- Changed local embedding default to false in Detect Entity Networks (DEN)
- Updated example notebooks for better consistency and reduced output verbosity
- Updated `detect_entity_networks/explore_networks.py` to handle `trimmed_attributes` as a DataFrame instead of list of tuples for better data consistency
- Added permission on gh workflow

### Removed
- Removed deprecated `app/workflows/security/` module (metaprompts moved to `intelligence_toolkit.AI.metaprompts`)
- Removed Required and Additional fields UI controls from schema builder (now automatically managed for OpenAI structured outputs)

### Fixed
- Fixed import paths in Match Entity Records workflow prompts
- Fixed import paths in Query Text Data workflow prompts
- Updated `.gitignore` to exclude `**.egg-info/` directories
- Fixed Generate Mock Data (GMD) workflow issues in data generation logic
- Fixed Compare Case Groups (CCG) API and dataframe building functionality
- Fixed Detect Case Patterns (DCP) workflow processing
- Fixed Query Text Data (QTD) answer builder and notebook examples
- Fixed torch dependency version constraints in pyproject.toml
- Fixed plotly installation in dependencies
- Fixed detect entity networks prepare_model edge case handling
- Fixed CSV file upload persistence in Extract Record Data workflow: uploaded CSV files and dataframes now persist when navigating between tabs by caching files and dataframes in session state and preserving the extraction mode selection
- Fixed Detect Case Patterns to gracefully handle cases with no converging patterns, returning empty DataFrame instead of single NaN row
- Added comprehensive unit tests for empty pattern detection scenario
- Fixed Detect Case Patterns `compute_attribute_counts()` to handle missing columns gracefully with warning message
- Fixed Detect Case Patterns `detect_patterns()` normalization to handle empty pattern DataFrames without division errors
- Fixed CSV error in detect entity networks report functionality
- Fixed entity network exploration to properly handle DataFrame-based trimmed attributes
- Fix typo on anonymize case data
- Fix macos instructions to install package

## [0.1.2] - 2024-10-15

### Added
- Live analysis of relevant chunks and thematic commentary in Query Text Data (QTD)
- Hierarchical community expansion for network analysis
- Download option for synthetic aggregates in Anonymize Case Data (ACD)
- Fabrication mode to ACD for enhanced data generation
- Local embedding model support per workflow
- Azure Marketplace deployment templates
- AWS deployment instructions
- Option to change embedding models for both local and OpenAI
- Async embedding operations for improved performance
- LanceDB integration for vector embeddings storage
- Retry decorator for LanceDB operations
- New workflows: Extract Record Data and Generate Mock Data
- Example outputs and tutorial structure for all workflows

### Changed
- Migrated from Poetry to UV for package management
- Updated OpenAI client to version >=1.37.1,<2.0.0
- Improved QTD query expansion and citation format
- Enhanced schema builder for OpenAI structured output compliance
- Text splitting now uses semchunk by token for better chunking
- Concurrent coroutines optimization for QTD embedding
- Updated torch installation (2.4.1 for non-macOS, 2.5.1 for macOS)
- Improved prompting to prevent content item duplication
- Enhanced data preparation and preprocessing steps
- Better error handling for QTD multi-file upload
- Replaced pdfplumber with pypdf for PDF processing

### Fixed
- Analysis fix for Query Text Data workflow (QTD)
- Entity matching algorithm bug fixes
- Build issues on Azure DevOps
- Local embedding and model compatibility issues
- Tokenizer issues on newer models
- Required field validation in schema builder
- Embedding shift bug
- Source bug in QTD
- Multi-file upload error handling
- CSV loading for raw files in QTD
- Null attribute value connections in Detect Entity Networks (DEN)
- Anonymize index bug (None to 0)
- Datetime quantization bug in data preparation
- Azure client authentication bug
- Delta count in Compare Case Groups (CCG) for temporal data
- Type mismatches and unbound variable errors
- Docker image size optimization
- Executable (.exe) generation issues

### Security
- Bumped Jinja2 from 3.1.4 to 3.1.5 (CVE fix)
- Bumped Tornado from 6.4.1 to 6.4.2 (security update)
- Bumped Transformers from 4.46.1 to 4.48.0
- Bumped Cryptography from 43.0.0 to 43.0.1 (vulnerability fix)
