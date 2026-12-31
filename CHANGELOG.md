# Changelog

## [0.10.0](https://github.com/zwldarren/llm-proxy/compare/v0.9.0...v0.10.0) (2026-12-31)


### Features

* **chat:** move reasoning effort into model picker and unify web search ([76aee1a](https://github.com/zwldarren/llm-proxy/commit/76aee1aba14de71e6a439cc27bb3ed9573552300))
* **providers:** redesign quota UI with used/remaining toggle and pace marker ([72030fc](https://github.com/zwldarren/llm-proxy/commit/72030fcbff00d01db5a3c0242c61c069be16292e))
* **quota:** add Kimi Code subscription quota ([25f3573](https://github.com/zwldarren/llm-proxy/commit/25f35738e3512a1893b64011bab2104f14b7f9af))
* **security,cli:** public /v1/models by default and SQLite-to-PostgreSQL migration ([6fc0a0c](https://github.com/zwldarren/llm-proxy/commit/6fc0a0ca55245bb00f3767714129201452edd5fe))
* **settings,security:** relax admin SSRF policy and switch web search to explicit save ([3daf3f4](https://github.com/zwldarren/llm-proxy/commit/3daf3f4f3601eeeee2796386adfbb7c8da244683))
* **web-search:** implement Codex /v1/alpha/search (web.run) ([32b021a](https://github.com/zwldarren/llm-proxy/commit/32b021a7ef4b6e617906aef5c50322113358ac64))


### Bug Fixes

* **cli:** harden SQLite-to-PostgreSQL migration ([51ace32](https://github.com/zwldarren/llm-proxy/commit/51ace3235b07ac3c04ddf0544d5de3e545e723ca))
* **frontend:** stop model catalog reload loop after session teardown ([8b9a8ef](https://github.com/zwldarren/llm-proxy/commit/8b9a8ef8922c0b48ce6c76f108bc4506adc3a510))
* **quota:** correct Kimi Code quota windows and parsing ([0dea0ca](https://github.com/zwldarren/llm-proxy/commit/0dea0ca1f01697748de28a746d36d5151eda26a6))
* **routing:** read body session ids for sticky keys and log wire model names ([ae59ebe](https://github.com/zwldarren/llm-proxy/commit/ae59ebe0396f265956cf258a43ff98c820d78355))


### Performance Improvements

* optimize log, usage, and batch queries and polling ([badd28c](https://github.com/zwldarren/llm-proxy/commit/badd28c9d55c91dc60647094a0b45de3989d8f4e))

## [0.9.0](https://github.com/zwldarren/llm-proxy/compare/v0.8.0...v0.9.0) (2026-12-31)


### Features

* **frontend:** added chat presets, TTS playback, and image request controls ([a5253ee](https://github.com/zwldarren/llm-proxy/commit/a5253eeeadf2444af2201137d3990d8d7e4fd0d1))
* **frontend:** expose session judge budget, step effort scaling, and async auditor settings ([bad2931](https://github.com/zwldarren/llm-proxy/commit/bad293131008cc828599a5e0523a12e16b3eac1c))
* **frontend:** reworked usage dashboard, quota cards, and local brand icons ([8d863b0](https://github.com/zwldarren/llm-proxy/commit/8d863b003a2ba83a2c022aa747f5d7ad882650ee))
* **models:** ranked sync sources and unified sync review dialog ([ba03285](https://github.com/zwldarren/llm-proxy/commit/ba032853f8e1cecc59566e851c349d50bffca8d0))
* **providers:** add Ollama Cloud provider and quota monitoring ([65ec79e](https://github.com/zwldarren/llm-proxy/commit/65ec79e373d0061bb7019df6f671fedb4be5fe4d))
* **providers:** added provider quota and balance monitoring ([be9d27c](https://github.com/zwldarren/llm-proxy/commit/be9d27c9f9f34a79c88c510394df04b6f727c370))
* **providers:** added usage-derived provider quota estimates ([e6fa29f](https://github.com/zwldarren/llm-proxy/commit/e6fa29f3f6c79810368d0ca74b6cb5cad4f2c56b))
* **routing:** add session judge budgets, verdict inheritance, and pivotal tool consults ([ab00a9b](https://github.com/zwldarren/llm-proxy/commit/ab00a9b2d669e00183dd9cf7f3c4ed3f18cdd081))
* **routing:** added graphics_3d and split writing/translation domains ([631d8c9](https://github.com/zwldarren/llm-proxy/commit/631d8c9fa867681ea660540bbed4d0331457e590))
* **routing:** added routing_benchmark_slug override for benchmark matching ([d1e416e](https://github.com/zwldarren/llm-proxy/commit/d1e416e062313559b597effa4a5c87f6413150d7))
* **routing:** cache-aware cost economics and tool-loop step effort scaling ([3e0ca68](https://github.com/zwldarren/llm-proxy/commit/3e0ca68f43286640d79a7cb5d874f92b8e10d3b8))
* **routing:** expanded task domains and added multi-source benchmark sync ([29ed163](https://github.com/zwldarren/llm-proxy/commit/29ed163d2cacb19fe93f62427c70d2c003be763d))
* **routing:** zero-manual implicit feedback detectors and async System One quality auditor ([8cc85ca](https://github.com/zwldarren/llm-proxy/commit/8cc85ca6e1ec7c74ad3abc8fb7b7c1c869297c25))


### Bug Fixes

* **frontend:** keep search icons above blurred inputs ([f96c36e](https://github.com/zwldarren/llm-proxy/commit/f96c36efb1a5b83a978f96c02408811b271f5cbd))
* **logs:** polish logs page UI/UX across desktop and mobile ([ef5dddf](https://github.com/zwldarren/llm-proxy/commit/ef5dddfc29343ce486482d519ad9ced4c2a58bec))
* **routing:** avoid unjudged tier ratchet and CJK nudge misclassification ([0bc653e](https://github.com/zwldarren/llm-proxy/commit/0bc653e75672b1ff3e6baa968f15b253a7ea8632))
* **routing:** handle inline tool results, abort target model, and audit trigger gaps ([087cc21](https://github.com/zwldarren/llm-proxy/commit/087cc21a177f7ff82b6821988f1dcefe937c3599))
* **web-search:** answer instead of failing at continuation depth cap ([4728377](https://github.com/zwldarren/llm-proxy/commit/472837766f9bed70851fc5f2a7f99c667f37ec4d))

## [0.8.0](https://github.com/zwldarren/llm-proxy/compare/v0.7.0...v0.8.0) (2026-12-29)


### Features

* **frontend:** overhauled settings pages and config forms ([e0952da](https://github.com/zwldarren/llm-proxy/commit/e0952dab5d4c873575931dd405432b3a727faa77))
* **frontend:** redesigned settings and account pages with topic directory ([164fafa](https://github.com/zwldarren/llm-proxy/commit/164fafa350703a7d7c2767de9bd34b7caa77963a))
* **routing:** semantic Signal C, per-task selection and adaptive routing ([40c5509](https://github.com/zwldarren/llm-proxy/commit/40c55091eee8f30ec93afe62cd4c7a3e338aeced))


### Bug Fixes

* **reasoning:** aligned cross-provider thinking handling ([9c9a11b](https://github.com/zwldarren/llm-proxy/commit/9c9a11bd8f787957dcd46792dcf960e31b31a945))
* **reasoning:** degrade missing chat reasoning echo to placeholder ([4a19f99](https://github.com/zwldarren/llm-proxy/commit/4a19f995ce602b2f474d3d0c6122abfe44b78760))
* **reasoning:** dropped placeholder injection for missing reasoning ([0ce3a76](https://github.com/zwldarren/llm-proxy/commit/0ce3a762200f8f0a91dd9f988bbeec471acf2d82))

## [0.7.0](https://github.com/zwldarren/llm-proxy/compare/v0.6.9...v0.7.0) (2026-12-27)


### Features

* **frontend:** add theme palette system and split oversized views ([1eae76e](https://github.com/zwldarren/llm-proxy/commit/1eae76ec9a67ee9147b6a42087ad14a1b6af2fff))


### Bug Fixes

* close wire-contract and provider audit findings ([d4fe04c](https://github.com/zwldarren/llm-proxy/commit/d4fe04cb29c7bd9b163ac8f0dea1165c22c6187d))
* **frontend:** track components/logs after anchoring gitignore rule ([5ca4087](https://github.com/zwldarren/llm-proxy/commit/5ca40878982813c7eeba253066fd18aec9202ea7))
* **streaming:** prefetch native streams so setup failures fall back ([0fde3a3](https://github.com/zwldarren/llm-proxy/commit/0fde3a3bc4e7e60c989414191fbcdb92f1590578))

## [0.6.9](https://github.com/zwldarren/llm-proxy/compare/v0.6.8...v0.6.9) (2026-12-21)


### Features

* **decisions:** supported image content parts across bridge adapters ([4b6c75c](https://github.com/zwldarren/llm-proxy/commit/4b6c75ce48bd5369bf8643c0061365a6fdd3b189))
* **frontend/components:** redesigned provider API key editor with reveal and undo ([3d6192d](https://github.com/zwldarren/llm-proxy/commit/3d6192d617dfcea6f612fd557e444a755f17ec8f))
* **providers:** added Command Code and Open Design providers ([395e3e6](https://github.com/zwldarren/llm-proxy/commit/395e3e611460e5a89a6c759420b4ec6d7bdb3937))


### Bug Fixes

* **providers:** harden session id resolution and provider header precedence ([421a9f9](https://github.com/zwldarren/llm-proxy/commit/421a9f98e675666fb2086fd947b20cc8514e9a72))
* **usage:** exclude cancelled 499 requests from success rate ([d70c1ab](https://github.com/zwldarren/llm-proxy/commit/d70c1ab04a1754b42c8b2d7961ade6c01bc50e31))
* **web_search:** fixed hosted web search handling across providers and protocols ([1a1868f](https://github.com/zwldarren/llm-proxy/commit/1a1868f31acc4f3acc8cd33414af1bf3362d9c44))

## [0.6.8](https://github.com/zwldarren/llm-proxy/compare/v0.6.7...v0.6.8) (2026-12-16)


### Features

* **openai_chatgpt:** Repaired Responses bodies for ChatGPT subscription backend ([d83184f](https://github.com/zwldarren/llm-proxy/commit/d83184fd2a7202b5bb92ebf437b20461bd4bf4dc))
* **providers:** added per-provider API key ring with weighted selection ([c98bcd5](https://github.com/zwldarren/llm-proxy/commit/c98bcd52f02e3b685fd9c2c431aedc602fc9828e))


### Bug Fixes

* **openai:** preserved reasoning state across streaming and replay ([4d3ecfc](https://github.com/zwldarren/llm-proxy/commit/4d3ecfc002ad7a5782b86b95f4812817ff5d8c4f))

## [0.6.7](https://github.com/zwldarren/llm-proxy/compare/v0.6.6...v0.6.7) (2026-12-15)


### Bug Fixes

* **providers:** carry session cache affinity and cache-write usage across Responses ([f135c13](https://github.com/zwldarren/llm-proxy/commit/f135c13c3997e8a583e5d0750db43204134837bc))

## [0.6.6](https://github.com/zwldarren/llm-proxy/compare/v0.6.5...v0.6.6) (2026-12-15)


### Features

* **logs:** name missing measurements instead of a bare dash ([60c9949](https://github.com/zwldarren/llm-proxy/commit/60c9949985cdbbe475a0d33f725788f2a6070d8f))
* **media:** carry audio files and video references on the Responses wire ([1d562d6](https://github.com/zwldarren/llm-proxy/commit/1d562d6a8422f70bdae9dc137904fb26e7e7e41f))
* **media:** kept media output slots and gated routing by input modality ([d63b597](https://github.com/zwldarren/llm-proxy/commit/d63b597e84cb46bdfc2c68e9856f4b713c76d7e8))
* **reasoning:** added credential provenance and per-wire admission ([c5a1cc2](https://github.com/zwldarren/llm-proxy/commit/c5a1cc2097640c24793e0c875e3b0f754fc3e034))
* **roles:** learned system/developer role preferences from errors ([a9c5cfd](https://github.com/zwldarren/llm-proxy/commit/a9c5cfdd480795fcce20a9003f3af00f691d3f1f))


### Bug Fixes

* **providers:** fixed provider health tracking across selection, streams, and routing ([298a2ca](https://github.com/zwldarren/llm-proxy/commit/298a2ca7fb48163ccdfee7fe8b9a48ff59a8f9a1))

## [0.6.5](https://github.com/zwldarren/llm-proxy/compare/v0.6.4...v0.6.5) (2026-12-11)


### Features

* **media:** route file images, video and tool media to each upstream ([4d9baae](https://github.com/zwldarren/llm-proxy/commit/4d9baaee420793510bb60be10aaee6d55c2f11ca))

## [0.6.4](https://github.com/zwldarren/llm-proxy/compare/v0.6.3...v0.6.4) (2026-12-10)


### Features

* **observability:** record the terminal finish reason in log metadata ([7533d02](https://github.com/zwldarren/llm-proxy/commit/7533d0283937d553ea7ce7f59977c7d7562616d9))
* **opencode:** resolve the per-model wire dialect from catalog data before the plan ([42b7839](https://github.com/zwldarren/llm-proxy/commit/42b7839aa0ba0ddb259505e8d4bcfee683bf79fe))
* **web-search:** add Brave, Exa, and Firecrawl search providers ([c7887c9](https://github.com/zwldarren/llm-proxy/commit/c7887c9fb6b60d81a93a1a8329879e707a97a322))
* **web-search:** added provider registry, DeepSeek search, and admin catalog ([996a936](https://github.com/zwldarren/llm-proxy/commit/996a936796cdc362a4f5b182562b1e5a769dd1b9))


### Bug Fixes

* **openresponses:** guard against null tool call names in streaming chunks ([c0a815d](https://github.com/zwldarren/llm-proxy/commit/c0a815d4c44dddc29a082fa6d2b1a4997dc794b7))


### Documentation

* **design:** restore the complete design reference in DESIGN.md ([7a70194](https://github.com/zwldarren/llm-proxy/commit/7a70194c31b5d9382818c5656fd2de0e745b8ee5))
* **design:** restructured the design spec into a token map with a full reference ([e6cf6e1](https://github.com/zwldarren/llm-proxy/commit/e6cf6e170794bd2196b23e5c2b692d44f070e707))
* **seo:** add GSC verification, JSON-LD schemas, 1280x640 OG image, and page metadata ([03909e1](https://github.com/zwldarren/llm-proxy/commit/03909e1a506639e97085d5fff64647fb0a0e34f9))
* **seo:** add VitePress sitemap, metadata tags, and LiteLLM comparison guide ([3a8e233](https://github.com/zwldarren/llm-proxy/commit/3a8e2339f72834229f2da2e5aa76439b23fe7d53))
* trim redundant comments and docstrings across the backend ([d16976e](https://github.com/zwldarren/llm-proxy/commit/d16976e9b19ef18b4bcfc1f60c4b02a08ae9a324))

## [0.6.3](https://github.com/zwldarren/llm-proxy/compare/v0.6.2...v0.6.3) (2026-12-09)


### Features

* **gemini-interactions:** added built-in tool step replay and mcp_server support ([76e5323](https://github.com/zwldarren/llm-proxy/commit/76e53237d8bb7c3860bb85954d82400fbacd3cad))
* **gemini:** mapped OpenAI image fields onto Gemini image config ([1ff8b78](https://github.com/zwldarren/llm-proxy/commit/1ff8b7868f04317a6ee4e4789a8c2d3fea880474))


### Bug Fixes

* **http:** align both backends' response surface and redirect policy ([47c3e33](https://github.com/zwldarren/llm-proxy/commit/47c3e330eec10c420957d099d0457a533b281fb6))
* **http:** stop double-decoding compressed upstream bodies ([023d207](https://github.com/zwldarren/llm-proxy/commit/023d20776b73280bea1ef5500ad22f67f0431367))


### Documentation

* cover the rebuilt console, bulk model import, and log detail ([29281e6](https://github.com/zwldarren/llm-proxy/commit/29281e635eae7b28075af397bd6b40ae6ee730b4))

## [0.6.2](https://github.com/zwldarren/llm-proxy/compare/v0.6.1...v0.6.2) (2026-12-06)


### Features

* **frontend/components:** Added log detail navigation, wide mode, and header rows ([b9c560b](https://github.com/zwldarren/llm-proxy/commit/b9c560b5d16959fa8be478952b74a626a01015c8))
* **models:** added batch import, edit and delete for models ([792f4ff](https://github.com/zwldarren/llm-proxy/commit/792f4ff9b0c979aa53213f81d6387c975b152a5c))
* **providers:** added the openai-chatgpt OAuth provider end to end ([1d35ecf](https://github.com/zwldarren/llm-proxy/commit/1d35ecfb17c643a6e92e4fe0ae5c7841dd805823))
* **ui:** rebuild the console as Flight-Plate Telemetry ([e9a2767](https://github.com/zwldarren/llm-proxy/commit/e9a276753c10b13594549292ea6b7a4721d3ffc1))
* **usage:** walk a fresh install to its first request ([2644603](https://github.com/zwldarren/llm-proxy/commit/26446031a0193ab46d34e33a232b25e713ba7dd1))


### Bug Fixes

* **logs:** name audit events from the backend's classification ([c6bd097](https://github.com/zwldarren/llm-proxy/commit/c6bd097605adb5440a65340eeeb193caf4db14d9))
* **models:** read a stored status outside the vocabulary as unset ([2a10605](https://github.com/zwldarren/llm-proxy/commit/2a106051ac3c7a7ea287c1363a0e58a1aa2ea533))
* **observability:** keep masked headers on rejected and audit rows ([db2a8fd](https://github.com/zwldarren/llm-proxy/commit/db2a8fddc3d892530c4d35088b39525150c391e9))
* **observability:** prune usage in manual cleanup and sweep on window change ([e5c37d2](https://github.com/zwldarren/llm-proxy/commit/e5c37d28d8e0add2d6a365f9f062c56fef796bc6))
* **providers:** harden the openai-chatgpt OAuth flow ([bc11459](https://github.com/zwldarren/llm-proxy/commit/bc11459ba4fb0cef89b32d48fc0c3d0bae22a786))
* **ui:** label form fields, name dialogs, group the long panels ([d3ab7d1](https://github.com/zwldarren/llm-proxy/commit/d3ab7d1e6acde0050253048647ef89b7e45b9b7d))
* **ui:** stop offering actions that need models or providers ([2943a7b](https://github.com/zwldarren/llm-proxy/commit/2943a7bc88f1b8db5d2c22448337ccfe85317539))
* **usage:** bucket daily and hourly usage in UTC ([a8cb9cc](https://github.com/zwldarren/llm-proxy/commit/a8cb9cc594b3a09caa5cd5c46499aa034fdb0080))


### Performance Improvements

* **database:** give background writers their own connection pool ([562e410](https://github.com/zwldarren/llm-proxy/commit/562e410a40886d2e6ac62d7ab969ad3a7e946a34))
* **processing:** reuse per-request lookups on the saturation path ([4217a6f](https://github.com/zwldarren/llm-proxy/commit/4217a6f53e1e4f2668be4fe7e1c92f2fe4614848))


### Documentation

* publish the gateway benchmark and link it from the README ([e35161b](https://github.com/zwldarren/llm-proxy/commit/e35161b961e8f27f5d646490d8297434194b6407))
* rewrite the README around a logo header and capability table ([efba9f7](https://github.com/zwldarren/llm-proxy/commit/efba9f7aecc7bcd90256bc4bcf765d4b8c73075f))
* tighten the site prose and correct stale details ([32ce3f4](https://github.com/zwldarren/llm-proxy/commit/32ce3f4cd2fa60ca2dba3f95f9e89d5725274f4e))

## [0.6.1](https://github.com/zwldarren/llm-proxy/compare/v0.6.0...v0.6.1) (2026-11-23)


### Features

* **billing:** price cache writes by cache lifetime ([ab5b2e4](https://github.com/zwldarren/llm-proxy/commit/ab5b2e41e2771c3c859c2fdee72222aed3643c69))
* **budget:** check the budget on spending requests, not reads ([be10112](https://github.com/zwldarren/llm-proxy/commit/be101121fb51fce5dccb85ca926ef9261b6be358))
* **cors:** reflect the headers a preflight asks for ([e4fd469](https://github.com/zwldarren/llm-proxy/commit/e4fd469986a860386a05d9c93a3aca81af3afa64))
* **frontend:** give a typed 24-hour clock a field of its own ([cf92a56](https://github.com/zwldarren/llm-proxy/commit/cf92a56d089959e60ec32cc205326383cfdab92f))
* **frontend:** handled linked identities during OIDC provider removal ([d114e39](https://github.com/zwldarren/llm-proxy/commit/d114e395023c5c166c0ae38a81b262a2e8273ca5))
* **frontend:** resolve brand icons from the full Lobe catalog ([451fc77](https://github.com/zwldarren/llm-proxy/commit/451fc7764222b78d9fd97478c0801aeaaec7f6b7))
* **frontend:** state a peak band once, not once per clock range ([993c0e8](https://github.com/zwldarren/llm-proxy/commit/993c0e82b2b8098f2142af3d5c04871be30b6edc))
* **thinking:** passed thinking parameters through verbatim ([b464d8b](https://github.com/zwldarren/llm-proxy/commit/b464d8b07b31845b757c35950b33850f58a5c660))


### Bug Fixes

* **frontend:** seed the model form with its routing profile cleared ([0dcf147](https://github.com/zwldarren/llm-proxy/commit/0dcf14767e8ddc0cf4e7de52ec1e736bacef3a04))
* **frontend:** stack a confirm above the surface it guards ([f9e04d5](https://github.com/zwldarren/llm-proxy/commit/f9e04d5d3721218d2c69975fab1671769b075ead))
* **openresponses:** speak the 2026-11 Responses API parity it claims ([99300f6](https://github.com/zwldarren/llm-proxy/commit/99300f67c6ae31b6c4f2a061a92ce6af41fc8ed3))


### Documentation

* **design:** re-derive DESIGN.md from the shipped console ([bd23226](https://github.com/zwldarren/llm-proxy/commit/bd23226034ae648f179657bcaa550660840a3d18))

## [0.6.0](https://github.com/zwldarren/llm-proxy/compare/v0.5.5...v0.6.0) (2026-11-12)


### ⚠ BREAKING CHANGES

* **frontend:** the command palette is no longer rendered by `AppLayout`. It is mounted once in `App.vue`, for a signed-in session, because a per-layout copy meant one dialog and one Cmd/Ctrl+K handler per live view. A surface that renders `AppLayout` outside the console shell — and so used to inherit the palette — now has to mount `CommandPalette` itself.

### Features

* **console-auth:** add Resend as a second email transport ([1aea044](https://github.com/zwldarren/llm-proxy/commit/1aea0446d0ef44cba760ecdb2f04f9c34e7f4bdb))
* **frontend:** configure Resend and send a test email from instance sign-in ([29ca470](https://github.com/zwldarren/llm-proxy/commit/29ca470ad4facc4f883e0197cb7a022dba1ae157))
* **gemini:** added decision 1 as a system one upstream ([8fb4cf5](https://github.com/zwldarren/llm-proxy/commit/8fb4cf54e457bf56ce7290f1ae9939073df26516))
* **routing:** split a priority group's traffic with a mapping weight ([f6a3b26](https://github.com/zwldarren/llm-proxy/commit/f6a3b2627ce2cc29d2f2c2622a952cb973a9ce58))


### Bug Fixes

* **anthropic:** count the prompt usage a terminal delta reports ([7c4834d](https://github.com/zwldarren/llm-proxy/commit/7c4834df920f1fb5f5f2a106a1a3339a78fcfe03))
* **console-auth:** keep a saved Resend key when the masked field is cleared ([cb77392](https://github.com/zwldarren/llm-proxy/commit/cb7739215cf591eef940c91c2736e821f3fc4ab6))
* **frontend:** attach the labels, names and widths that were only implied ([5e6f260](https://github.com/zwldarren/llm-proxy/commit/5e6f260a60d8e7f9e3b1a81e2d4ab7f61a20e4f6))
* **frontend:** draw the budget bar once, and stop calling an unknown spend zero ([1f9bd88](https://github.com/zwldarren/llm-proxy/commit/1f9bd8845b2276893b02075ac535713a9729c5ff))
* **frontend:** drop dead style hooks and the mono treatment on prose ([89ff88c](https://github.com/zwldarren/llm-proxy/commit/89ff88ca36c325a761e3f1ed81b4e553788706ff))
* **frontend:** give a table's first order and its reset the same direction ([17faa10](https://github.com/zwldarren/llm-proxy/commit/17faa10be65ad9abebf4f3268081a6ed31e3f689))
* **frontend:** give the config forms and pricing cells accessible names ([2e8dd62](https://github.com/zwldarren/llm-proxy/commit/2e8dd6271bfcea3554413ff8225f22d3380f5282))
* **frontend:** give the log rows real icons and the skeleton the real geometry ([d20f38e](https://github.com/zwldarren/llm-proxy/commit/d20f38e071f25a768b9bf58f889353d5d481ce74))
* **frontend:** keep a failed refresh on the log tab that failed ([fd0880f](https://github.com/zwldarren/llm-proxy/commit/fd0880f67f91c384cf7879692f8103eeb4099205))
* **frontend:** keep config edits, and their attribution, from being lost ([b48228a](https://github.com/zwldarren/llm-proxy/commit/b48228a344c7eda67b89cde0c3a5b787d7f3e40d))
* **frontend:** keep the delete dialog open while a deletion is running ([08697d3](https://github.com/zwldarren/llm-proxy/commit/08697d3a3dcb4d15538dde3dacae019be6f61f23))
* **frontend:** let the number be data and the words be words ([2171dd7](https://github.com/zwldarren/llm-proxy/commit/2171dd7f37ed94a165736eac5b8c611989ad5d0b))
* **frontend:** make the tables and the pager fit the column they sit in ([63e8d24](https://github.com/zwldarren/llm-proxy/commit/63e8d2489b7958fab8a32d941b323fa014cb5c30))
* **frontend:** measure the tables, not the window, when hiding columns ([dd2f91b](https://github.com/zwldarren/llm-proxy/commit/dd2f91bcd928f88247206a858b289a54141c6cde))
* **frontend:** mount the command palette once, clear its header corner ([01c27c3](https://github.com/zwldarren/llm-proxy/commit/01c27c341438e23967bf169c3f2207aa27c6afd5))
* **frontend:** name the row action buttons after the row they act on ([f4cab34](https://github.com/zwldarren/llm-proxy/commit/f4cab341bcb93863a72d20e1c19f00f00aec363e))
* **frontend:** put back the labels and voices the console was mixing up ([fa8bfcd](https://github.com/zwldarren/llm-proxy/commit/fa8bfcd3dcbe858d1fee5663ad0be92f0f3af60b))
* **frontend:** put the settings cards on the same padding grid ([ec6a0b8](https://github.com/zwldarren/llm-proxy/commit/ec6a0b845d361d8d173aaae92dc2ba3e2eedb2d8))
* **frontend:** read money at its own scale, and keep the log detail in one language ([f243324](https://github.com/zwldarren/llm-proxy/commit/f243324f67075d8d6b3ce91b9eeba2d22aea1589))
* **frontend:** read the key's usage sheet as a panel, not a card grid ([2aa2ff3](https://github.com/zwldarren/llm-proxy/commit/2aa2ff3ef5499c97758869a1e312fe1f6c1357e3))
* **frontend:** round the megabyte fields honestly and stop borrowing the search icon ([5b0bb7a](https://github.com/zwldarren/llm-proxy/commit/5b0bb7a2a4224b98a7c3bb7a1b288dd8baed74c5))
* **frontend:** say a settings save error once, not once per row ([747803b](https://github.com/zwldarren/llm-proxy/commit/747803bb1a5bb49ee3e08cf0d23375d39e4e62bf))
* **frontend:** show an unknown spend as unknown, not as zero ([c779465](https://github.com/zwldarren/llm-proxy/commit/c77946503cf57729769105302eed2fa0cc9d51c5))
* **frontend:** stack a settings row on a phone and stop the ragged figures ([b76c237](https://github.com/zwldarren/llm-proxy/commit/b76c2377b4830b1977f156f587b1e653bdf5a585))
* **frontend:** stop printing backend identifiers and dead ends at the operator ([49ccccd](https://github.com/zwldarren/llm-proxy/commit/49ccccd4e1c7092b731bc9356e56f451f742b064))
* **frontend:** stop the collapsed nav rail swallowing its own clicks ([25d04cd](https://github.com/zwldarren/llm-proxy/commit/25d04cdaa18a292a00cd0606d72fa85636bf0ddc))
* **frontend:** stop the dashboard and the filter strip from lying about state ([0ee806d](https://github.com/zwldarren/llm-proxy/commit/0ee806d6d6600563bd5b62814751f903f6000abc))
* **frontend:** stop the logs view lying about what it does not know ([d58bc7b](https://github.com/zwldarren/llm-proxy/commit/d58bc7b7652642583e56194d48ee3a9b3eaf9c4f))

## [0.5.5](https://github.com/zwldarren/llm-proxy/compare/v0.5.4...v0.5.5) (2026-11-07)


### Features

* **batch:** run OpenAI-compatible batch jobs on three upstreams (ADR-0058) ([7005d4b](https://github.com/zwldarren/llm-proxy/commit/7005d4b1a54b74cb5db9113f218b9a95c582c1bb))
* **security:** hash passwords with Argon2id and API keys as SHA-256 digests (ADR-0059) ([5b5ea41](https://github.com/zwldarren/llm-proxy/commit/5b5ea419706ae471433a86dc26fca64e7fa1ff46))


### Bug Fixes

* **frontend:** follow the primary pointer in the 44px touch floor ([12faa5d](https://github.com/zwldarren/llm-proxy/commit/12faa5deaaf8bb62514fcd67a92fbb97e492f1a9))
* **frontend:** keep the usage chart data tables out of sight in Firefox ([4a32a6a](https://github.com/zwldarren/llm-proxy/commit/4a32a6af6245538ad896e1724785ca87400be45e))
* **frontend:** let the usage dashboard fill the viewport ([1fbd117](https://github.com/zwldarren/llm-proxy/commit/1fbd117113dae074b333a31a426f7916a0b8491e))
* **gemini:** stop sending parameters generateContent rejects ([a929a7e](https://github.com/zwldarren/llm-proxy/commit/a929a7e41134b5e13f49d96f873e17698224d9b5))
* **observability:** report a rejected OTLP batch once, with the backend named ([611091a](https://github.com/zwldarren/llm-proxy/commit/611091a00da0add6e03495c526639ff2588d1444))

## [0.5.4](https://github.com/zwldarren/llm-proxy/compare/v0.5.3...v0.5.4) (2026-11-05)


### Features

* **billing:** price peak/off-peak windows and service tiers (ADR-0053) ([7cbc431](https://github.com/zwldarren/llm-proxy/commit/7cbc4311b321d492a55d66f7701825922c65ff74))
* **console:** build the dialog, sheet and tab shells once, and close the a11y audit ([1f70d99](https://github.com/zwldarren/llm-proxy/commit/1f70d993ccafff3c978bce343940fed62e89ec72))
* **console:** give each team member one labeled actions menu ([8c74112](https://github.com/zwldarren/llm-proxy/commit/8c74112692562f06418ab80fe0eef25464bacade))
* **console:** let a passkey satisfy the second factor (ADR-0049) ([a9bafa4](https://github.com/zwldarren/llm-proxy/commit/a9bafa470c21180e34d09a46409a91e28b467c1a))
* **console:** make the models.dev sync one review surface and one write ([b2e5ff3](https://github.com/zwldarren/llm-proxy/commit/b2e5ff39c7079093ea250be29a2403c9580ca248))
* **images:** accept GPT Image 2.6 GIF and SVG output on generations ([3d25c20](https://github.com/zwldarren/llm-proxy/commit/3d25c20a10a5c3341ba85e626a7baa6e4123e2d1))
* **opencode:** default to the v2 lane roots and honor Goose/Amp sessions (ADR-0055, ADR-0056) ([6be883b](https://github.com/zwldarren/llm-proxy/commit/6be883b662c2a10f283eebb5b168a03ba0a06ef4))
* **provider-selection:** pin each conversation to one provider by default (ADR-0054) ([a28d835](https://github.com/zwldarren/llm-proxy/commit/a28d8351e9b31dc42d7bda26a85c8b9ee24bf2d9))


### Bug Fixes

* **frontend:** restore Web Storage in the vitest environment ([22766f4](https://github.com/zwldarren/llm-proxy/commit/22766f4035714e27996bdd5ab29957634163d318))


### Documentation

* rewrite the README and publish a Simplified Chinese docs site ([d190cef](https://github.com/zwldarren/llm-proxy/commit/d190cef0065e6a0c333e1148393be981ebe7769c))

## [0.5.3](https://github.com/zwldarren/llm-proxy/compare/v0.5.2...v0.5.3) (2026-10-31)


### Features

* **auth:** rebuild the vestibule and validate the instance sign-in form ([684c62f](https://github.com/zwldarren/llm-proxy/commit/684c62f5987e62e03f26934e3fef1bf4e8ce42c2))
* **console-auth:** make console sign-in invite-only and passwordless (ADR-0049) ([80a594e](https://github.com/zwldarren/llm-proxy/commit/80a594ef2535b280d757124c07162cfd48e39974))
* **frontend:** rebuild sign-in and the account workspace around the new auth (ADR-0049) ([6dfc0e9](https://github.com/zwldarren/llm-proxy/commit/6dfc0e94ef9796dfaa7cd26209f99d2198d35b92))
* **opencode:** pin conversations to a stable upstream session id ([ae03ea4](https://github.com/zwldarren/llm-proxy/commit/ae03ea4b3c03e7b5c59f1455fc35de1ef7cff8a8))
* **settings:** make instance settings admin-only and give preferences an account tab ([c674df2](https://github.com/zwldarren/llm-proxy/commit/c674df2db52c126f5b5ce4925a1823f183dc814c))


### Bug Fixes

* **console:** contain a render crash instead of blanking the console ([aae511b](https://github.com/zwldarren/llm-proxy/commit/aae511bf587044ad1dafd844bd797abb8f433c18))
* **docker:** drop stale frontend/patches COPY ([637e7c4](https://github.com/zwldarren/llm-proxy/commit/637e7c4733a81aa0ffad26f18055913f378e76f9))
* **security:** mask tracing credentials in the read shape ([63e1311](https://github.com/zwldarren/llm-proxy/commit/63e13119df03834b2f736b05723b4301bc99c964))
* **tracing:** let LangSmith store the run and keep passthrough output ([cccbf8e](https://github.com/zwldarren/llm-proxy/commit/cccbf8e60e7e4628b90fc1997b360d8e1e49f290))
* **tracing:** render the passthrough body through the bounded renderer ([2015920](https://github.com/zwldarren/llm-proxy/commit/2015920adec662b945a3c539b04a86e4daec62db))
* **web-search:** stop the SearXNG input offering results the schema rejects ([6904784](https://github.com/zwldarren/llm-proxy/commit/6904784137a4505c4028e339f66141a65cb1f6a2))


### Documentation

* **console-auth:** document invites, passkeys, 2FA, OIDC and password reset ([39264f8](https://github.com/zwldarren/llm-proxy/commit/39264f86bcca8aeec75fd7ac8eb4d646580cd513))

## [0.5.2](https://github.com/zwldarren/llm-proxy/compare/v0.5.1...v0.5.2) (2026-10-26)


### Features

* **providers:** add Ollama speech endpoint compatibility ([4fd5bc3](https://github.com/zwldarren/llm-proxy/commit/4fd5bc321019f29d1f9e93834ee0c1c1ddb99edb))
* **tracing:** export traces to OTLP collectors and LangSmith ([ddd5d9d](https://github.com/zwldarren/llm-proxy/commit/ddd5d9dd272308327f0d5c37bbc36fb40dbae38f))
* **tracing:** expose the Langfuse content mode in the dashboard ([c339faa](https://github.com/zwldarren/llm-proxy/commit/c339faac4cbb48083a50b720d866b0bd4f25146c))


### Bug Fixes

* **auth:** bind credentials to account state and make each guess cost ([c525e4e](https://github.com/zwldarren/llm-proxy/commit/c525e4e0d073f9c5ca213fcb417c74aea5b59c2b))
* close three edge cases on the request and cleanup paths ([c7e9cff](https://github.com/zwldarren/llm-proxy/commit/c7e9cff33393ba267f60852c03692d43d2787476))
* **deps:** bound decompression and MCP session slots ([2f1de23](https://github.com/zwldarren/llm-proxy/commit/2f1de23bfe6e5c6e957790d744a94f433d1813a8))
* **logs:** keep secrets, and client widths, out of the log pipeline ([0b1a9d0](https://github.com/zwldarren/llm-proxy/commit/0b1a9d09c6066a68f7dd0867d8f9aa53881d8a15))
* **providers:** keep provider API keys encrypted at rest ([0f6335f](https://github.com/zwldarren/llm-proxy/commit/0f6335f2869204263a744aed70fc248983420916))
* **security:** close the second-axis review of the hardening series ([d91271d](https://github.com/zwldarren/llm-proxy/commit/d91271da6ed58eb2744ca395e7e7eb119c1f06e4))
* **ssrf:** refuse internal hosts for user-supplied endpoints ([da73352](https://github.com/zwldarren/llm-proxy/commit/da7335286cf301685edbfd11f2e5b9cebb5cb30e))
* **startup:** initialize encryption before the fail-fast config load ([1b5e29b](https://github.com/zwldarren/llm-proxy/commit/1b5e29bc0c19e58e147e6b651331bbd285bac87b))
* **streaming:** keep model text out of the frame framing ([2fc367f](https://github.com/zwldarren/llm-proxy/commit/2fc367f269a82bbb0c5fcbf29e3ef79fcc5595c4))
* **team:** align member management with documented behavior ([20ae853](https://github.com/zwldarren/llm-proxy/commit/20ae8535d82aa03f5793a94fa0f975230cd01f4a))
* **tracing:** export Langfuse content by default again ([32f8061](https://github.com/zwldarren/llm-proxy/commit/32f8061b67648d90b153ce397e705fb10effc0f8))
* **web-search:** treat empty options as enable-with-defaults on every wire ([b25dbce](https://github.com/zwldarren/llm-proxy/commit/b25dbce7c46aa36bab542569a155b9a01d61469e))
* **ws:** charge every socket turn what HTTP charges ([c60cb33](https://github.com/zwldarren/llm-proxy/commit/c60cb335ac4ef46e409484785b646647dd11ef5d))


### Performance Improvements

* cut request-path CPU in middleware and background writers ([b196f59](https://github.com/zwldarren/llm-proxy/commit/b196f59672a6331eb5c175e12038b42a0110e0a4))


### Documentation

* **admin:** correct the personal tracing endpoint path ([43a00a9](https://github.com/zwldarren/llm-proxy/commit/43a00a9f64b6ad4a5616955355a74e34fdad6b68))
* **security:** record the socket quotas, tracing rule and MCP bounds ([651762c](https://github.com/zwldarren/llm-proxy/commit/651762c3bdd0d252a4fb80071938a01ab06d9fc4))

## [0.5.1](https://github.com/zwldarren/llm-proxy/compare/v0.5.0...v0.5.1) (2026-10-23)


### Features

* **logs:** record fallbacks and reported zeros as queryable log facts ([3b362fe](https://github.com/zwldarren/llm-proxy/commit/3b362fe275540a6fb8cab2624945896155e1776c))
* **observability:** one observation per request, projected to each sink ([e49c1a2](https://github.com/zwldarren/llm-proxy/commit/e49c1a2a146c907f9ffb70cb7f41d7c419a4a1dd))
* **rerank:** a retrieval protocol, and a provider that speaks its own dialect (ADR-0040, ADR-0041) ([8507e40](https://github.com/zwldarren/llm-proxy/commit/8507e40d0d8428228aa62780a277100cae8a3ddf))
* **tracing:** trace every request type with its own Langfuse content ([605dc43](https://github.com/zwldarren/llm-proxy/commit/605dc43657ace42abc6aad40520d3b73d3f5381c))


### Bug Fixes

* **cohere:** read the double-typed ApiMeta counters as counts ([d4b19bf](https://github.com/zwldarren/llm-proxy/commit/d4b19bf5811d77b3bbe9e3ef834b8929ba773d7a))
* **frontend:** keep LogsView's lazy children out of the test's imports ([dbaca80](https://github.com/zwldarren/llm-proxy/commit/dbaca80aaf303685949f57bc5bcf8107e6eadbeb))
* **logging:** keep the reason a provider failed when bodies are off ([f084677](https://github.com/zwldarren/llm-proxy/commit/f08467766b3123a9ffc3cde01cd3f483b6abda70))
* **openresponses:** carry cache_write_tokens in every usage payload ([a78e2da](https://github.com/zwldarren/llm-proxy/commit/a78e2da2358c241690514db0eab22fb5ad3cdcf0))
* **openresponses:** carry every detail counter into the terminal snapshot ([52e6ec9](https://github.com/zwldarren/llm-proxy/commit/52e6ec9b98f5a6fa74cdf798c9cf4a4d40ed3aa8))
* **openresponses:** fold every provider's usage shape into the terminal snapshot ([01d7c31](https://github.com/zwldarren/llm-proxy/commit/01d7c31829118f01d5125afc8d28f828dfa5f850))
* **openresponses:** hold the terminal snapshot until the trailing usage lands ([26c5c66](https://github.com/zwldarren/llm-proxy/commit/26c5c665fd181e7031a1b5ca718abce19bc25f13))
* **rerank:** carry relevant_spans back and keep document objects open ([9a3cbe9](https://github.com/zwldarren/llm-proxy/commit/9a3cbe92ec3423680fcc5ad8f55ee449c858c9c2))


### Documentation

* **openresponses:** correct the access_programs rationale ([68512c6](https://github.com/zwldarren/llm-proxy/commit/68512c6e4cea1f7397b72258e9b53d36cf21704b))

## [0.5.0](https://github.com/zwldarren/llm-proxy/compare/v0.4.1...v0.5.0) (2026-10-20)


### ⚠ BREAKING CHANGES

* **auth:** one key gate owns the auth sequence
* **streaming:** one segment accumulator owns canonical block assembly

### Features

* **gemini:** gate request shapes on the model family, cache what the wire cannot carry (ADR-0039) ([bde5fca](https://github.com/zwldarren/llm-proxy/commit/bde5fcaa8d93081e7dbd6543259695edf66c72e2))
* **minimax:** speak MiniMax's vocabulary on every wire ([fd45080](https://github.com/zwldarren/llm-proxy/commit/fd45080b7bffbe7afc52f06af5c4de0b22c17de3))
* **providers:** add OpenCode gateway adapters with per-model dialect routing ([24bb8cd](https://github.com/zwldarren/llm-proxy/commit/24bb8cdb822cb648c7eb6f5e8b80f2ec9e6e1a1a))
* **routing:** a fallback ladder, a corpus export, a cost-quality readout ([e673eee](https://github.com/zwldarren/llm-proxy/commit/e673eeea249d4ea59a47e16761dbafb6078f5a95))
* **routing:** warm experience store, ask-shaped classifier input, label flywheel ([e060776](https://github.com/zwldarren/llm-proxy/commit/e060776e2b2b45b9fee2579993bc70881b8f64e5))
* **tools:** a hosted tool is a dialect fact, not a function (ADR-0038) ([7775d82](https://github.com/zwldarren/llm-proxy/commit/7775d827cd8b1d63ca87304a900d8e5520cfe1d5))


### Bug Fixes

* address open-code-review findings from the routing/streaming/auth work ([552ff65](https://github.com/zwldarren/llm-proxy/commit/552ff6554530b66464b4bea94a058f00ccbcc400))
* **anthropic:** clamp the wire onto the official Messages shapes ([2df34ae](https://github.com/zwldarren/llm-proxy/commit/2df34ae57336d1c0c6f0a3b63b7180c26a9a6507))
* **streaming:** take the 499 verdict before the stop token can forge it ([420754b](https://github.com/zwldarren/llm-proxy/commit/420754b2b7987fe41dda3978034b96855ba55017))


### Code Refactoring

* **auth:** one key gate owns the auth sequence ([76e1366](https://github.com/zwldarren/llm-proxy/commit/76e13667b4accbc380fbe44add61b8e4f4fde1d8))
* **streaming:** one segment accumulator owns canonical block assembly ([1f63d74](https://github.com/zwldarren/llm-proxy/commit/1f63d740fec9cf73724392c830beb892d24a4cf0))

## [0.4.1](https://github.com/zwldarren/llm-proxy/compare/v0.4.0...v0.4.1) (2026-10-11)


### Bug Fixes

* **deps:** require sqlalchemy[asyncio] so greenlet ships at runtime ([43e9110](https://github.com/zwldarren/llm-proxy/commit/43e9110fdbf5ad3d1c71fb7a2cc8bec40aa65bca))
* **docker:** bypass uv run re-sync at container start ([2f53628](https://github.com/zwldarren/llm-proxy/commit/2f5362886198d842e465ea5e536e63c1f3da4a5e))
* **test:** compare the committed OpenAPI spec structurally ([6ff8ac7](https://github.com/zwldarren/llm-proxy/commit/6ff8ac76b2b37f296a2e5afed4f778d59affc2d0))

## [0.4.0](https://github.com/zwldarren/llm-proxy/compare/v0.3.1...v0.4.0) (2026-10-11)


### ⚠ BREAKING CHANGES

* **python:** adopt 3.15 idioms — PEP 810 lazy imports, frozendict, sentinel
* **routing:** `not_low_anchor` now defaults to False and an unset gate no longer consults every turn; console and docs carry the same posture.
* **security:** deployments that relied on the always-on API-key IP lockout lose it on upgrade. Public instances must enable Settings -> Security -> API Key IP Lockout.

### Features

* **health:** report which store actually holds the rate-limit windows ([c49c466](https://github.com/zwldarren/llm-proxy/commit/c49c466d6df98194ac25d8acf0722c4bbf776916))
* **routing:** drop the embedding signal (Signal C) and its ML stack ([c8ab589](https://github.com/zwldarren/llm-proxy/commit/c8ab589c443e8763edba26c18fb7031ef4f60c64))
* **routing:** repair the ensemble, close the judge gate, bar verdict consumption ([c212846](https://github.com/zwldarren/llm-proxy/commit/c21284656679be0bd0ed09ee5160a4b33adf4217))
* **routing:** ship the not_low_anchor judge gate and the clarified tier rubric ([50efb71](https://github.com/zwldarren/llm-proxy/commit/50efb719fcc30b260806bd651b95c56011e422e3))
* upgrade to Python 3.15 and adopt 3.15 language features ([1315d00](https://github.com/zwldarren/llm-proxy/commit/1315d003d1367dd7c46bb2c86f449caf5468feae))


### Bug Fixes

* address the second review pass on the merged refactor series ([20216eb](https://github.com/zwldarren/llm-proxy/commit/20216eb65ce475572913f0e7f64df87e537d3d47))
* **billing:** bill every web-search continuation hop ([046cb73](https://github.com/zwldarren/llm-proxy/commit/046cb73fe78ed2dad9123ff024226b55d8e4af20))
* **ci:** drop removed smart-routing extra; use python:3.15-rc-slim image ([597419b](https://github.com/zwldarren/llm-proxy/commit/597419ba3829398721eff55ce5b1cf298c5f5a5d))
* **config:** address review findings on the server settings registry ([dff1859](https://github.com/zwldarren/llm-proxy/commit/dff1859417a9ea768d5f2a04a007210558dd63b5))
* **docker:** skip dev group in production image ([aa47cb0](https://github.com/zwldarren/llm-proxy/commit/aa47cb06edd2192eeef62520e093a5905ce7b70e))
* **observability:** keep the provider-info search count monotonic ([5bafaec](https://github.com/zwldarren/llm-proxy/commit/5bafaec9e880304a415ed8c87385e21bbcc49bd1))
* **observability:** reach the Langfuse generation across the streaming task boundary ([d153521](https://github.com/zwldarren/llm-proxy/commit/d153521bb7c220d2bfe55e798900fd0ebb58a986))
* **ollama:** report tool_calls when the model produced them ([ab186e9](https://github.com/zwldarren/llm-proxy/commit/ab186e9661a70a9621e8197109c1a6e7cfcd1a57))
* **ratelimit:** give every bucket its own window and harden the limiter ([18a0992](https://github.com/zwldarren/llm-proxy/commit/18a0992ee874d53cc8c3a331101d41e8a3d9d777))
* **ratelimit:** make the Redis check-and-record one atomic script ([7e5542c](https://github.com/zwldarren/llm-proxy/commit/7e5542cf1341a52fe6bf262ac4d2867de776099e))
* **release:** bump the published OpenAPI version with the release ([497eb6d](https://github.com/zwldarren/llm-proxy/commit/497eb6d886d04306b3a2735ffc037bb54499e79e))
* **security:** make "disable rate limiting" cover every auth-path throttle ([85f8d4b](https://github.com/zwldarren/llm-proxy/commit/85f8d4b61e198ceb215c772a8587aa1b74e0c65e))
* **streaming:** keep the transformer module importable on its own ([442282d](https://github.com/zwldarren/llm-proxy/commit/442282d524f591dcee02c48f6edd4cbf08c3b105))
* **streaming:** tell a clean close at stream end from an abandonment ([a75a4f9](https://github.com/zwldarren/llm-proxy/commit/a75a4f9b1dd4972aaf57b80a17d02c4fefe7a394))
* **usage:** repair the facts the seam's first review found lost ([c1f9cc5](https://github.com/zwldarren/llm-proxy/commit/c1f9cc5a0459771ccf3d2e081e24595c59a877cc))
* **web-search:** attribute streamed searches to the request's user ([5f81f7f](https://github.com/zwldarren/llm-proxy/commit/5f81f7f5ef04720cfa1879f2f6fead7661ee4395))


### Documentation

* **adr:** give the server settings registry its own number ([a8ddb99](https://github.com/zwldarren/llm-proxy/commit/a8ddb99f27584820a883c41af206b9522f1dae5d))
* **adr:** point the superseded usage decisions at the intake seam ([c96671a](https://github.com/zwldarren/llm-proxy/commit/c96671a1dc376a1bf9923a0e428f7dccd1714270))
* **adr:** record the declared web-search transformer seam ([cfd4d92](https://github.com/zwldarren/llm-proxy/commit/cfd4d9253a8b4cce5050d61aa124c96672bb9d5c))
* **adr:** record the server settings registry decision ([5550bdf](https://github.com/zwldarren/llm-proxy/commit/5550bdf3ac1eaf1502c813415bdc9fdb2718b19e))
* **config:** finish repointing the server settings registry at ADR-0026 ([8b2aea4](https://github.com/zwldarren/llm-proxy/commit/8b2aea4a9a381f44317399f665741fa6148d1dfb))
* **context:** name the provider declaration and where it is asserted ([5d05adc](https://github.com/zwldarren/llm-proxy/commit/5d05adc8a00097471332c1dd324c46c7c1d7375f))


### Code Refactoring

* **python:** adopt 3.15 idioms — PEP 810 lazy imports, frozendict, sentinel ([d836ec2](https://github.com/zwldarren/llm-proxy/commit/d836ec2e466c60e08622278dca367cb17d452205))

## [0.3.1](https://github.com/zwldarren/llm-proxy/compare/v0.3.0...v0.3.1) (2026-10-08)


### Features

* **decisions:** serve /v1/decisions through a provider-side bridge ([bb313bf](https://github.com/zwldarren/llm-proxy/commit/bb313bf5371959bc9f97efcd5cc7b2cca0cae855))
* **frontend:** add a sticky settings section index with anchor scrolling ([13d5b64](https://github.com/zwldarren/llm-proxy/commit/13d5b64ec0b7522f85c6080ae7c8625e7b769090))
* **routing:** add a routing judge for the ambiguity band ([2aabea4](https://github.com/zwldarren/llm-proxy/commit/2aabea4ace951ca155726c5b234c03a1867e6489))


### Bug Fixes

* address the review findings on the seam refactor series ([85d61eb](https://github.com/zwldarren/llm-proxy/commit/85d61eb05f8e6073ba8c35ac1273c2f8840b7de0))
* **chat:** surface failed generations and stop cutting long streams ([ee330c8](https://github.com/zwldarren/llm-proxy/commit/ee330c851fa29c3a344afd91f4dec7a9e656fd1f))
* **frontend:** keep the kept-alive logs view out of other pages' ?tab= ([c67b5f3](https://github.com/zwldarren/llm-proxy/commit/c67b5f35847c20c4d229cd47399dcf798d742b44))
* **frontend:** make the model pickers retryable and retire the run tray ([0c5698c](https://github.com/zwldarren/llm-proxy/commit/0c5698c8902ad7cca630b23b81e218aea4112367))
* **observability:** stop losing Langfuse traces and double-counting tokens ([5ab1c53](https://github.com/zwldarren/llm-proxy/commit/5ab1c53cdf15ff7d32232c7cca445e485d5fed02))
* **web-search:** default a blank Ollama base URL to the hosted endpoint ([baea5cc](https://github.com/zwldarren/llm-proxy/commit/baea5ccf90f26a0257c4fd6073adc272a9b7b746))
* **web-search:** keep search results when a conversation is replayed ([6854d42](https://github.com/zwldarren/llm-proxy/commit/6854d425109306ee587973071edbeca61a36b845))


### Documentation

* **frontend:** sync DESIGN.md with the implemented nav rail ([665af13](https://github.com/zwldarren/llm-proxy/commit/665af134f7fa7acb5591af1a783ff6a0abae7fa8))

## [0.3.0](https://github.com/zwldarren/llm-proxy/compare/v0.2.9...v0.3.0) (2026-10-06)


### ⚠ BREAKING CHANGES

* **systemone:** adds the `systemone` request type, the `typesafe` provider type and `POST /v1/systemone` to the `/v1` contract. The shared OpenRouter cost predicate now rejects a boolean or zero `usage.cost` instead of billing it as USD 1.0. No existing endpoint, provider config or payload changes shape.

### Features

* **openapi:** publish a generated /v1 contract in the docs ([1795736](https://github.com/zwldarren/llm-proxy/commit/1795736630a4aa5b7b611a124b11797ba0068335))
* **systemone:** add System One evaluation across TypeSafe, OpenRouter and Ollama ([08f0387](https://github.com/zwldarren/llm-proxy/commit/08f03879a51fed8b4a10453de297e81589041bea))
* **systemone:** gate /v1/systemone on a capability flag and log its payloads ([4e97763](https://github.com/zwldarren/llm-proxy/commit/4e97763a11d913ebea5965004bf84a63c0a7e2ef))


### Bug Fixes

* **anthropic:** keep beta blocks, tool results and token counts faithful ([886f575](https://github.com/zwldarren/llm-proxy/commit/886f5754fd2d35befc574a35193544679f7dd631))
* **config:** apply settings and derived caches on every worker ([06281c5](https://github.com/zwldarren/llm-proxy/commit/06281c5c5c13ad6e8f8ae2105e17ab941796ba77))
* **logging:** enforce the body switch at the store and log rejections ([40b71fb](https://github.com/zwldarren/llm-proxy/commit/40b71fb4ffe34f538537d014093d6f49d7552f2f))
* **openai:** keep Responses fields, tool controls and annotations on the converted path ([8ae1616](https://github.com/zwldarren/llm-proxy/commit/8ae1616e8eb0db4028037e01536502e202831e78))
* **openapi:** pin the published spec version to the release version ([acc768d](https://github.com/zwldarren/llm-proxy/commit/acc768d1799f827c310f146c70c14f13964d8d94))
* **qwen:** forward image extension fields and drop phantom audio routes ([c760a37](https://github.com/zwldarren/llm-proxy/commit/c760a3745e4bf34a68749c05ebde6f8894a3a4ea))
* **web-search:** report the real failure reason, provider and query in logs ([6584415](https://github.com/zwldarren/llm-proxy/commit/658441560966a4d17f14265043f610226c6a6b0b))

## [0.2.9](https://github.com/zwldarren/llm-proxy/compare/v0.2.8...v0.2.9) (2026-09-30)


### Features

* **logs:** surface cache token counts on the log list ([a06e019](https://github.com/zwldarren/llm-proxy/commit/a06e019b3839b9d5b2bac058504d8b61044b655b))
* **models:** give list mode the table's column grammar ([f27a549](https://github.com/zwldarren/llm-proxy/commit/f27a549c84e27e4351e78d9e50f44a276ba537ab))
* **usage:** break hourly buckets down by model in the trends chart ([ba2a978](https://github.com/zwldarren/llm-proxy/commit/ba2a9783266f1a3bd0875333263e20f2e6d4f786))


### Bug Fixes

* **config:** decode bytes generation token so peer workers refresh ([a4f99fd](https://github.com/zwldarren/llm-proxy/commit/a4f99fd663c9c60943cf8cf67e941a7b6aea0488))
* **ui:** keep tooltips closed when focus moves programmatically ([8665f30](https://github.com/zwldarren/llm-proxy/commit/8665f30125d85c7dc5a6fe0255810fd61af512f3))


### Performance Improvements

* **logging:** cap stored bodies and reclaim space on retention sweeps ([b4f7c3b](https://github.com/zwldarren/llm-proxy/commit/b4f7c3bc85c53622970df8c9bd4dae22bf7b7862))

## [0.2.8](https://github.com/zwldarren/llm-proxy/compare/v0.2.7...v0.2.8) (2026-09-28)


### Features

* **usage:** add hourly token breakdown and model drill-down ([ad584f7](https://github.com/zwldarren/llm-proxy/commit/ad584f79028acc56a3d5f167ac854139a472f0f3))


### Bug Fixes

* **anthropic:** emit input_tokens exclusive of cache counters ([0acd0b4](https://github.com/zwldarren/llm-proxy/commit/0acd0b4ea45c96bc8f50c4e48a1832e19aa27b45))
* **reasoning:** keep thinking and encrypted reasoning faithful end to end ([5b84b42](https://github.com/zwldarren/llm-proxy/commit/5b84b4263ba194c25f71cf8180644cfb40a37f4e))
* **routing:** fall back on any provider error while one remains ([e937b4e](https://github.com/zwldarren/llm-proxy/commit/e937b4ea07820243b41ae5109c623c66125d6be7))

## [0.2.7](https://github.com/zwldarren/llm-proxy/compare/v0.2.6...v0.2.7) (2026-09-25)


### Features

* **serialization:** map files and media across provider wires ([43b4542](https://github.com/zwldarren/llm-proxy/commit/43b454278aed6ff29a34ac7d896e63c101b64384))


### Bug Fixes

* **config:** add "default" sentinel so per-adapter policy defaults apply ([81ec72d](https://github.com/zwldarren/llm-proxy/commit/81ec72d69818ca4b00c0e67b9bee4b8141b21bbe))
* **config:** refresh worker config when a peer process changes it ([28c5cda](https://github.com/zwldarren/llm-proxy/commit/28c5cdae0b575647443db22c8f150797590e2bcd))
* **openai:** align rebuilt Responses requests with the API reference ([4141b51](https://github.com/zwldarren/llm-proxy/commit/4141b51893babfd1681f1403bc5cecc2f722598d))
* **openai:** degrade audio to text and expand document content chunks ([ca1690b](https://github.com/zwldarren/llm-proxy/commit/ca1690b56e3e4977d2e9f0b617b50cdd39b962e4))
* **openai:** rebuild Responses content parts from Chat Completions shapes ([f967f18](https://github.com/zwldarren/llm-proxy/commit/f967f188b1f2f3a2a90ac2ac9dd23e279de8275e))
* **openresponses:** preserve input_image file_id on requests ([9fd6beb](https://github.com/zwldarren/llm-proxy/commit/9fd6beba0d7f5619ab529e1d981d86db59be1568))
* **serialization:** accept loose image payloads and reject unrepresentable ones ([beea060](https://github.com/zwldarren/llm-proxy/commit/beea060269d9a6651041a02a23bcbe647c01aa3d))
* **serialization:** map files and media onto blocks providers accept ([4a4902e](https://github.com/zwldarren/llm-proxy/commit/4a4902e8651a6fa7d34053c25104f21d2f8850eb))
* **serialization:** stop dropping files and media when routing across providers ([dff9d0a](https://github.com/zwldarren/llm-proxy/commit/dff9d0ac670e91efb3d4839f802b62638b6089ec))


### Documentation

* an FAQ section on how files/media map across providers (file_id is ([dff9d0a](https://github.com/zwldarren/llm-proxy/commit/dff9d0ac670e91efb3d4839f802b62638b6089ec))

## [0.2.6](https://github.com/zwldarren/llm-proxy/compare/v0.2.5...v0.2.6) (2026-09-23)


### Features

* **logging:** prune usage records on the log retention window ([35fde51](https://github.com/zwldarren/llm-proxy/commit/35fde511b44648c0d6ce6cd5a0d54336aad5c5dd))
* **logging:** reassemble streamed response bodies for request logs ([eaaf47f](https://github.com/zwldarren/llm-proxy/commit/eaaf47f5fa194e9fa635e231e23ff69388989abf))
* **mcp:** guide operators to the command allowlist when adding servers ([3db468d](https://github.com/zwldarren/llm-proxy/commit/3db468db3e9622bee15d6aa7833ffaf629f86799))
* **openresponses:** make tool_search-discovered tools callable ([d27b010](https://github.com/zwldarren/llm-proxy/commit/d27b010591e1f9e96d94b698c3b22b42233e6549))
* **openrouter:** extend native passthrough to Messages and media endpoints ([e926871](https://github.com/zwldarren/llm-proxy/commit/e926871d9bf0eded47a6ff8b97fd3b7c0df76666))
* **openrouter:** forward native Responses and app attribution ([b4e5a7c](https://github.com/zwldarren/llm-proxy/commit/b4e5a7c9b89090716aabe88898e52a77e4869a02))


### Bug Fixes

* **anthropic:** keep safeguard_results on the converted response path ([f4e0fe7](https://github.com/zwldarren/llm-proxy/commit/f4e0fe78bd62abf7c03ad28cc8f717080ae9557f))
* **frontend:** align page-header icon and polish filter/search surfaces ([2673f9b](https://github.com/zwldarren/llm-proxy/commit/2673f9bb49d087c2100284e38230bd1d919f9a4d))
* **frontend:** close a11y gaps and align data surfaces with the design system ([c568435](https://github.com/zwldarren/llm-proxy/commit/c5684355253827ec648c64b4423239ab3944cd52))
* **frontend:** resolve audit findings across performance, a11y, and docs ([f9cb70a](https://github.com/zwldarren/llm-proxy/commit/f9cb70aa96f3c3e3a607d2bcee6343a74eb86d43))
* **logging:** classify /v1/models as an endpoint, not an audit event ([9d86f4f](https://github.com/zwldarren/llm-proxy/commit/9d86f4f95015db90acb136c432ce2aa63b89ec41))
* **openai-compatible:** force include_usage on every conversion tier ([0183e4b](https://github.com/zwldarren/llm-proxy/commit/0183e4b05a5f0cd014b29bb481e5ad7317c83a55))

## [0.2.5](https://github.com/zwldarren/llm-proxy/compare/v0.2.4...v0.2.5) (2026-09-17)


### Features

* **chat:** made the console protocol-aware per endpoint ([e9217fe](https://github.com/zwldarren/llm-proxy/commit/e9217fed90423b4ce5007e757d7003dce96e1216))


### Bug Fixes

* **security:** disable login lockout by default and stream-measure body limits ([ada53a5](https://github.com/zwldarren/llm-proxy/commit/ada53a5c82de99dd22f59ff38d04d4c7ffba0e78))
* **usage:** dedup cache-read tokens across dialect columns ([8999150](https://github.com/zwldarren/llm-proxy/commit/8999150cf94abdee7974bbccdf0e9a59b32b4838))


### Performance Improvements

* **api:** skip idle middleware and trim per-request allocations ([90f1881](https://github.com/zwldarren/llm-proxy/commit/90f188198df8d57f1274a7c7d1d53bc23348eb84))
* **deploy:** multi-worker defaults and a bounded database pool ([8836ddc](https://github.com/zwldarren/llm-proxy/commit/8836ddc23b6780324f01ed849a7475ea1c3ecd9c))
* **http:** added an aiohttp outbound backend ([902d76e](https://github.com/zwldarren/llm-proxy/commit/902d76e88ea799980287614d5255a1da72a3eccb))
* **proxy:** cut per-request CPU on the gateway hot path ([17f7322](https://github.com/zwldarren/llm-proxy/commit/17f732254db1aa53e9108555bd2b6b013351431b))

## [0.2.4](https://github.com/zwldarren/llm-proxy/compare/v0.2.3...v0.2.4) (2026-09-15)


### Features

* **api-keys:** added deny-all states for api key model and mcp server lists ([b53dfdb](https://github.com/zwldarren/llm-proxy/commit/b53dfdb611837a0e244e2e0eb57994b4e7e85c34))
* **api-keys:** allowed members to restrict MCP servers on their own keys ([8d5284f](https://github.com/zwldarren/llm-proxy/commit/8d5284fd9e42b57896f84f9076f8778c3a84b658))
* **cors:** exposed trace headers to browser clients ([8474694](https://github.com/zwldarren/llm-proxy/commit/84746945d383dd711788f193b6b8e147aeb2df67))
* **observability:** kept log rows with scrubbed bodies when body logging disabled ([621a0d0](https://github.com/zwldarren/llm-proxy/commit/621a0d09c50bc6e9a76a65f3eda3bf1d4a60964c))
* **pricing:** added context-based pricing tiers ([495cd75](https://github.com/zwldarren/llm-proxy/commit/495cd7562fd9a253c7c5db022b27b2c1da505ebd))
* **providers:** add vLLM and SGLang adapters ([7d790c5](https://github.com/zwldarren/llm-proxy/commit/7d790c5e6fa7b561ec958c12c0b52e199b6e0c05))


### Bug Fixes

* **docker:** allowed docker compose to run without a .env file ([967b192](https://github.com/zwldarren/llm-proxy/commit/967b192ed8add3242d35d84eb6483aa979009585))
* **frontend:** let the provider dialog create keyless providers ([b4d3285](https://github.com/zwldarren/llm-proxy/commit/b4d3285e09c8e3ca53612860b4897ddbabbbc9c8))
* **protocols:** accept base_url aliases and trailing slashes on API paths ([8edd3ae](https://github.com/zwldarren/llm-proxy/commit/8edd3aefc760a509997aec2fc3ca69787f72f69e))
* **router:** used hasOwn for admin route prefetch filter ([5fa5e79](https://github.com/zwldarren/llm-proxy/commit/5fa5e7967e85454f85ed80186c180a829e2baaf9))
* **serialization:** drop proxy-internal markers at the outbound chokepoint ([a137392](https://github.com/zwldarren/llm-proxy/commit/a137392b71e54a220d958b0e821ce257066ed5d1))


### Performance Improvements

* **api:** replaced BaseHTTPMiddleware stack with pure ASGI middlewares ([56c9400](https://github.com/zwldarren/llm-proxy/commit/56c94007428ce3216f4f7ed37b54be6305870b10))


### Documentation

* added VitePress documentation site with GitHub Pages deployment ([9599a89](https://github.com/zwldarren/llm-proxy/commit/9599a895eee68214170dde01020162737ee94931))
* **adr:** accepted context pricing tiers design ([79bb119](https://github.com/zwldarren/llm-proxy/commit/79bb1194bdf9b8bc0f79b406110413ed237b6af9))
* **docs:** polished docs theme, guides, and markdown-it dependency ([6d3fa64](https://github.com/zwldarren/llm-proxy/commit/6d3fa64fdda76dcde37af829d6a1a5feb002f147))

## [0.2.3](https://github.com/zwldarren/llm-proxy/compare/v0.2.2...v0.2.3) (2026-09-12)


### Features

* surfaced provider cache-read tokens in usage records ([cb7a030](https://github.com/zwldarren/llm-proxy/commit/cb7a03081e539c71de81d5726c39e20a3c5744a3))
* **version:** show exact git commit when checkout is not a clean tagged release ([b468078](https://github.com/zwldarren/llm-proxy/commit/b46807873ae721338e7b41626d6e622f5cd0c7f9))


### Bug Fixes

* **billing:** report unknown cost instead of fake $0.00 for unpriced models ([3f9b6a6](https://github.com/zwldarren/llm-proxy/commit/3f9b6a62b617fa904d5fb3592391fb3cab983d59))
* **images:** support GPT Image 2.5 quality tiers and custom resolutions ([8311645](https://github.com/zwldarren/llm-proxy/commit/83116450cb0f303884ce60274fc332021e0d4c0f))

## [0.2.2](https://github.com/zwldarren/llm-proxy/compare/v0.2.1...v0.2.2) (2026-09-08)


### Features

* **frontend:** replace loading spinners with geometry-mirroring skeletons ([e84a723](https://github.com/zwldarren/llm-proxy/commit/e84a7239e40cbfd8c60c5e5a0bb92d50cc053e77))
* **models:** add models.dev-aligned display attributes to catalog and management ([00ecbea](https://github.com/zwldarren/llm-proxy/commit/00ecbeaf65534bfb01d4351cb2d9510f98fb1191))
* **models:** sync capability/metadata fields from models.dev alongside pricing ([d0a1196](https://github.com/zwldarren/llm-proxy/commit/d0a11962397c5de2f37b32547eab94786c06efbd))
* **models:** unify catalog and management behind a single role-switched /models route ([a4b4e6c](https://github.com/zwldarren/llm-proxy/commit/a4b4e6c31e4dee72d058dabda39eea88e72893ac))
* **streaming:** tolerate no-space SSE field framing from upstreams ([b5afe3f](https://github.com/zwldarren/llm-proxy/commit/b5afe3f093ddab8479dca68fd02904dc5ee3bb8c))


### Bug Fixes

* **ci:** type-annotate anthropic pending usage dict; sort test imports ([2ca26a8](https://github.com/zwldarren/llm-proxy/commit/2ca26a8a89c8fd5e1d3e5f18439b45bf403a0ce4))
* **ci:** use valid GitHub expression for stable tag enable in Docker workflow ([d64afc2](https://github.com/zwldarren/llm-proxy/commit/d64afc23dfecd005c939d844b781b008ec206555))
* **gemini:** align serialization with the live API (thoughtSignature, tools array, code execution) ([aa2c9ca](https://github.com/zwldarren/llm-proxy/commit/aa2c9cab595b98ee71df805881661f8a6731240a))
* **gemini:** promote STOP finish reason to tool_calls when tool calls produced ([ad0ac50](https://github.com/zwldarren/llm-proxy/commit/ad0ac501e3ec33a1dfc15be3c23659e94ffa6972))
* **migrations:** use sa.false() for boolean server defaults ([01209c3](https://github.com/zwldarren/llm-proxy/commit/01209c370595b5d5f7b7d2b9ff3a719cc6cab090))

## [0.2.1](https://github.com/zwldarren/llm-proxy/compare/v0.2.0...v0.2.1) (2026-09-01)


### Features

* **anthropic:** support 2026 tool types, beta usage, and diagnostics ([059c144](https://github.com/zwldarren/llm-proxy/commit/059c144cd4c8d69080942f8bcab228a08337cb5b))
* enable keepalive by default, SSE comment heartbeats, 499 on client disconnect ([c623070](https://github.com/zwldarren/llm-proxy/commit/c623070bd0803563635e6158e2914cd74ccd8864))
* harden Ollama provider serialization, streaming, and error handling ([1264c6b](https://github.com/zwldarren/llm-proxy/commit/1264c6ba3a0d95b99acd899fe2f539da560d1c93))
* **openresponses:** spec compliance for cancel, input_items, tiers, and Anthropic bridging ([a2c4763](https://github.com/zwldarren/llm-proxy/commit/a2c4763f1562f315d40a4094df8b7a78db22c5eb))
* **serialization:** cache-stable tool-call args and session-derived prompt_cache_key ([e39d0a3](https://github.com/zwldarren/llm-proxy/commit/e39d0a3fb6978482fd76ab3d55c4174ff848e7af))


### Bug Fixes

* address v0.2.0..HEAD review findings (keepalive, layering, billing) ([4f1ffaf](https://github.com/zwldarren/llm-proxy/commit/4f1ffaf62bdbb6b09f9a444e27ceba3a11ecffb3))
* **anthropic:** official-API-compliant lossless passthrough for native wire fields ([c3b04f2](https://github.com/zwldarren/llm-proxy/commit/c3b04f204238b50b2843d773206136b95e8e7a67))
* cascade model renames to model_experience rows ([ec98e5f](https://github.com/zwldarren/llm-proxy/commit/ec98e5fe4dbc7bf4e0d7f6b57e36362811e72f56))
* **frontend:** pricing-sync source recall, sidebar rail breakpoint, scrollbar styling ([4eb1f94](https://github.com/zwldarren/llm-proxy/commit/4eb1f94be8153233f0a5cce8c1b840c2298287ad))
* harden Ollama extras handling and dedupe stream header stashes ([60e9cc8](https://github.com/zwldarren/llm-proxy/commit/60e9cc810e87a79ddf43d3566dea7edadefd377b))

## [0.2.0](https://github.com/zwldarren/llm-proxy/compare/v0.1.0...v0.2.0) (2026-08-25)


### Features

* harden API key security and make smart-routing optional ([63cc0a9](https://github.com/zwldarren/llm-proxy/commit/63cc0a92a5657919b814d4a4851c22a5e9720df8))
* version display and update check in admin UI ([#1](https://github.com/zwldarren/llm-proxy/issues/1)) ([40e081d](https://github.com/zwldarren/llm-proxy/commit/40e081dbca9979679785044777df9309b1ea38cd))


### Bug Fixes

* make provider-types catalog tests hermetic ([a0c1b86](https://github.com/zwldarren/llm-proxy/commit/a0c1b86e7cf7147857653ba6491805f155332eaa))
