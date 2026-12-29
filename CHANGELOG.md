# Changelog

## [3.0.0](https://github.com/BioGeMT/agentomics-ml/compare/v2.1.0...v3.0.0) (2026-12-29)


### ⚠ BREAKING CHANGES

* log architectures to W&B ([#196](https://github.com/BioGeMT/agentomics-ml/issues/196))

### Features

* add a data processing agent that builds samples from collected files ([#200](https://github.com/BioGeMT/agentomics-ml/issues/200)) ([9c20403](https://github.com/BioGeMT/agentomics-ml/commit/9c2040350bf923a71a14404011f562f36cab8872))
* log architectures to W&B ([#196](https://github.com/BioGeMT/agentomics-ml/issues/196)) ([753d0ce](https://github.com/BioGeMT/agentomics-ml/commit/753d0ceb7f707081c6466de2bfad471e3c71878a))
* summarize reports across iterations ([#180](https://github.com/BioGeMT/agentomics-ml/issues/180)) ([96aa910](https://github.com/BioGeMT/agentomics-ml/commit/96aa91065169e27a293b4f51fc0ed1fc1da794bf))


### Bug Fixes

* enforce dataset preparation contract checks ([#210](https://github.com/BioGeMT/agentomics-ml/issues/210)) ([6fcd468](https://github.com/BioGeMT/agentomics-ml/commit/6fcd468fcfaa70fdde8e4dc2c077a5e1b997fb81))
* handle missing classes in classification scoring ([#214](https://github.com/BioGeMT/agentomics-ml/issues/214)) ([2e1fdd8](https://github.com/BioGeMT/agentomics-ml/commit/2e1fdd88e5fe8970151bce0ddae785eb3ae12885))
* reject non-finite validation scores as best iteration ([#211](https://github.com/BioGeMT/agentomics-ml/issues/211)) ([cec4e5d](https://github.com/BioGeMT/agentomics-ml/commit/cec4e5d8ee415dc59b8bde45e60ff2b0dac47511))
* show an error when a fork has no iterations left ([#204](https://github.com/BioGeMT/agentomics-ml/issues/204)) ([04f1b3e](https://github.com/BioGeMT/agentomics-ml/commit/04f1b3e933608182330cdd485906dfc19ebf3131))
* support nested model paths and script cwd in training check ([#213](https://github.com/BioGeMT/agentomics-ml/issues/213)) ([6ef52f7](https://github.com/BioGeMT/agentomics-ml/commit/6ef52f7958b6a442280514fb53aea326b43f1c35))

## [2.1.0](https://github.com/BioGeMT/agentomics-ml/compare/v2.0.0...v2.1.0) (2026-12-02)


### Features

* Agentomics desktop app that follows runs live over AG-UI ([#184](https://github.com/BioGeMT/agentomics-ml/issues/184)) ([7382796](https://github.com/BioGeMT/agentomics-ml/commit/7382796be82d348dce9b9cb446dacc5a1440e603))
* answer questions from fetched papers with a reader subagent ([#170](https://github.com/BioGeMT/agentomics-ml/issues/170)) ([050a011](https://github.com/BioGeMT/agentomics-ml/commit/050a0113e5c8657657bce2531a6845a4c204d70c))
* log failed iteration causes to W&B ([#195](https://github.com/BioGeMT/agentomics-ml/issues/195)) ([bfce4b6](https://github.com/BioGeMT/agentomics-ml/commit/bfce4b6b7df2618f187e548e75a77fb56ca20260))
* log run metrics for the W&B dashboard via OpenTelemetry ([#189](https://github.com/BioGeMT/agentomics-ml/issues/189)) ([f0485f2](https://github.com/BioGeMT/agentomics-ml/commit/f0485f275b1c48cf29473d00a2ee9198c86a90bf))
* ship the desktop app with each release ([#202](https://github.com/BioGeMT/agentomics-ml/issues/202)) ([47c1fcf](https://github.com/BioGeMT/agentomics-ml/commit/47c1fcfa57ae407db2eca6d35edacb3a6c465b24))
* Supplementary aware planner ([#193](https://github.com/BioGeMT/agentomics-ml/issues/193)) ([156e82c](https://github.com/BioGeMT/agentomics-ml/commit/156e82c13149f9a3775fa026c4a335861794328c))


### Bug Fixes

* recover retained split strategy ([#197](https://github.com/BioGeMT/agentomics-ml/issues/197)) ([3099282](https://github.com/BioGeMT/agentomics-ml/commit/3099282fbfb603af69418520b204ef4412b82a69))


### Performance Improvements

* incentivize all resources usage ([#198](https://github.com/BioGeMT/agentomics-ml/issues/198)) ([7d28c91](https://github.com/BioGeMT/agentomics-ml/commit/7d28c91a17268c957890ded0d7ce4a853b9efc27))

## [2.0.0](https://github.com/BioGeMT/agentomics-ml/compare/v1.3.0...v2.0.0) (2026-11-20)


### ⚠ BREAKING CHANGES

* extract MLTask interface ([#190](https://github.com/BioGeMT/agentomics-ml/issues/190))

### Features

* extract MLTask interface ([#190](https://github.com/BioGeMT/agentomics-ml/issues/190)) ([ca43f69](https://github.com/BioGeMT/agentomics-ml/commit/ca43f695b0fd5713f2e13a52bb7cf56bd176842f))


### Bug Fixes

* install ddgs with pip for ARM64 releases ([#192](https://github.com/BioGeMT/agentomics-ml/issues/192)) ([f900a5e](https://github.com/BioGeMT/agentomics-ml/commit/f900a5ea6d463e19f0946de05eebca6639e0fb03))

## [1.3.0](https://github.com/BioGeMT/agentomics-ml/compare/v1.2.0...v1.3.0) (2026-11-16)


### Features

* add a data collection agent that downloads public data for a task ([#187](https://github.com/BioGeMT/agentomics-ml/issues/187)) ([3a745ed](https://github.com/BioGeMT/agentomics-ml/commit/3a745ed01cac6be36b5e01fe4db513ad3b94b9c8))
* cross-iteration memory ([#169](https://github.com/BioGeMT/agentomics-ml/issues/169)) ([0610927](https://github.com/BioGeMT/agentomics-ml/commit/0610927a2d254a39887b055753d77347577ab541))
* paper fetch ([#163](https://github.com/BioGeMT/agentomics-ml/issues/163)) ([585aed3](https://github.com/BioGeMT/agentomics-ml/commit/585aed34eb4fe91a5bc0431248a461e8da0e048a))


### Bug Fixes

* bump pydantic-ai to 2.66 ([#185](https://github.com/BioGeMT/agentomics-ml/issues/185)) ([4072f09](https://github.com/BioGeMT/agentomics-ml/commit/4072f09d3233a15e425f1b3115284fd645f8b36d))
* keep the iteration when prediction exploration fails ([#177](https://github.com/BioGeMT/agentomics-ml/issues/177)) ([5501414](https://github.com/BioGeMT/agentomics-ml/commit/55014147e9a1a2733f33241bd43b218951e36c4b))
* use the openai responses and openrouter model classes ([#186](https://github.com/BioGeMT/agentomics-ml/issues/186)) ([3fe9b08](https://github.com/BioGeMT/agentomics-ml/commit/3fe9b08060c784e15729cda26fc90397e592afd9))

## [1.2.0](https://github.com/BioGeMT/agentomics-ml/compare/v1.1.0...v1.2.0) (2026-10-14)


### Features

* add a/b test runner ([#171](https://github.com/BioGeMT/agentomics-ml/issues/171)) ([cb3b399](https://github.com/BioGeMT/agentomics-ml/commit/cb3b399e98a46ce7ab373c50a855e6bd6a5a7110))
* Improve inference CLI and update tests ([#166](https://github.com/BioGeMT/agentomics-ml/issues/166)) ([dc353bb](https://github.com/BioGeMT/agentomics-ml/commit/dc353bba818febf8daa728c092d06a87076383bc))


### Bug Fixes

* bump pydantic-ai to 2.55 and wandb to 0.30 ([#175](https://github.com/BioGeMT/agentomics-ml/issues/175)) ([820d882](https://github.com/BioGeMT/agentomics-ml/commit/820d882138db3f0b60f3b67f1155a47031e0b7a3))
* forward proxy settings to docker dev build ([#164](https://github.com/BioGeMT/agentomics-ml/issues/164)) ([0d11d7a](https://github.com/BioGeMT/agentomics-ml/commit/0d11d7a6283e83413ee2d879ba7d0c35aad8aba6))
* olllama model selection ([#172](https://github.com/BioGeMT/agentomics-ml/issues/172)) ([ef77cd7](https://github.com/BioGeMT/agentomics-ml/commit/ef77cd7be5ba5742503c67b0bc8ea0c0ff322079))
* planner iter bugdet prompt ([#173](https://github.com/BioGeMT/agentomics-ml/issues/173)) ([2e7f3bf](https://github.com/BioGeMT/agentomics-ml/commit/2e7f3bfe106be3935bec7a41170f099cf90b63cd))


### Performance Improvements

* reuse validation predictions in prediction exploration ([#174](https://github.com/BioGeMT/agentomics-ml/issues/174)) ([501a27d](https://github.com/BioGeMT/agentomics-ml/commit/501a27d80c0a640f7d56bb0eca57e2c13bd74614))

## [1.1.0](https://github.com/BioGeMT/agentomics-ml/compare/v1.0.6...v1.1.0) (2026-08-24)


### Features

* restore fm ([#157](https://github.com/BioGeMT/agentomics-ml/issues/157)) ([a50debb](https://github.com/BioGeMT/agentomics-ml/commit/a50debbe97029f558949c479d230b42574db94cc))


### Bug Fixes

* bash tool docstring ([#158](https://github.com/BioGeMT/agentomics-ml/issues/158)) ([f399686](https://github.com/BioGeMT/agentomics-ml/commit/f39968600ca74e6d2d8ded57a3f0c34ab63d1f98))
* update docs paper link ([#160](https://github.com/BioGeMT/agentomics-ml/issues/160)) ([ae52380](https://github.com/BioGeMT/agentomics-ml/commit/ae523800e8847215024b3f7f94ba0abae4398bc6))


### Performance Improvements

* parallelize conda-pack environment export ([#156](https://github.com/BioGeMT/agentomics-ml/issues/156)) ([37a4b1f](https://github.com/BioGeMT/agentomics-ml/commit/37a4b1f2d6a6d3bcc52bbc4b39d72a142eea7bca))

## [1.0.6](https://github.com/BioGeMT/agentomics-ml/compare/v1.0.5...v1.0.6) (2026-08-03)


### Bug Fixes

* Fix broken instructions for pypi publishing ([#154](https://github.com/BioGeMT/agentomics-ml/issues/154)) ([f3404fb](https://github.com/BioGeMT/agentomics-ml/commit/f3404fb463291a81ea0ccf262a491ee339e5c7a2))

## [1.0.5](https://github.com/BioGeMT/agentomics-ml/compare/v1.0.4...v1.0.5) (2026-08-03)


### Bug Fixes

* Easier developer dockerbuild ([#149](https://github.com/BioGeMT/agentomics-ml/issues/149)) ([2fb200c](https://github.com/BioGeMT/agentomics-ml/commit/2fb200ca3358adc93742ea9603b2fa6038ad85e0))
