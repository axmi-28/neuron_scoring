# `nscore.pipeline.rank_neuron` demo (qwen3-4b-it, mode both, 3 null labels)

tier: labels in the same tier are statistically tied (paired bootstrap < 0.9); z: vs. other neurons' labels.


## qwen3-8b 9/10358

| tier | aspect | pole | source | explanation | raw | z | pct | status |
|---|---|---|---|---|---|---|---|---|
| 0 | ACTIVATION | POSITIVE | oai_token-act-pair | words naming flavor and aroma notes in wine tasting descriptions (like tea, coffee, berries, spices, | 0.114 | 8.04 | 1.00 | ok |
| 1 | ACTIVATION | POSITIVE | np_max-act-logits | tea and coffee | 0.105 | 5.65 | 1.00 | ok |
| 0 | ACTIVATION | NEGATIVE | neuron-lens | wine and alcohol terms (wine, bordeaux, cellars, vintage) | 0.207 | 4.37 | 1.00 | ok |
| 1 | ACTIVATION | NEGATIVE | modelmapper | Wine and winemaking: wines, grapes, cellars, producers, and regional or quality designations such as | 0.195 | 4.35 | 1.00 | ok |
| 1 | ACTIVATION | NEGATIVE | modelmapper | Wine and wine-making terminology across languages, including wine regions, styles, grapes, and produ | 0.183 | 4.13 | 1.00 | ok |
| 1 | ACTIVATION | NEGATIVE | np_min-act-logits | wine | 0.142 | 2.12 | 1.00 | ok |
| 0 | STEERING | POSITIVE | neuron-personas | Student | 0.000 | -0.00 | 0.33 | ok |
| 0 | STEERING | NEGATIVE | modelmapper | Needed for: Wine | 1.000 | 20.00 | 1.00 | ok |
| 0 | STEERING | NEGATIVE | neuron-lens | wine, champagne and alcoholic beverages | 1.000 | 20.00 | 1.00 | ok |
| 0 | STEERING | NEGATIVE | persona-neurons | sommelier | 1.000 | 20.00 | 1.00 | ok |
| 0 | STEERING | NEGATIVE | neuron-personas | Wine Bottle | 1.000 | 20.00 | 1.00 | ok |

## qwen3-8b 31/4954

| tier | aspect | pole | source | explanation | raw | z | pct | status |
|---|---|---|---|---|---|---|---|---|
| 0 | ACTIVATION | POSITIVE | modelmapper | Primarily flying insects—especially moths and butterflies, but also flies, beetles, and mosquitoes—w | 0.051 | 4.41 | 1.00 | ok |
| 0 | ACTIVATION | POSITIVE | neuron-lens | wings and flying insects: butterfly, wing, flap | 0.049 | 4.01 | 0.83 | ok |
| 0 | ACTIVATION | NEGATIVE | modelmapper | Tokens cluster around crawling arthropods—especially insects and centipedes, with spiders and crabs  | 0.091 | 10.58 | 1.00 | ok |
| 0 | ACTIVATION | NEGATIVE | neuron-lens | crawling arthropods and insect life stages: ants, worms, larvae, instars | 0.062 | 9.89 | 1.00 | ok |
| 0 | ACTIVATION | NEGATIVE | modelmapper | Tokens are mostly insect names and insect-related terms, including Chinese characters, English words | 0.053 | 7.50 | 0.67 | ok |
| 0 | STEERING | POSITIVE | modelmapper | Needed for: Pterygota, Wing, Fly, Butterfly, Calliphoridae, and 4 more | 1.000 | 1.41 | 1.00 | ok |
| 0 | STEERING | POSITIVE | neuron-lens | wings and flight: wing, flying, flew, flutter | 1.000 | 1.41 | 1.00 | ok |

## qwen3-8b 24/2665

| tier | aspect | pole | source | explanation | raw | z | pct | status |
|---|---|---|---|---|---|---|---|---|
| 0 | ACTIVATION | POSITIVE | modelmapper | Aviation and air travel: airspace, airlines, airports, flights, aircraft, pilots, and aviation autho | 0.160 | 11.58 | 1.00 | ok |
| 0 | ACTIVATION | POSITIVE | modelmapper | Aviation and air travel: aircraft, airlines, airports, flights, pilots, airspace, and related agenci | 0.158 | 11.40 | 1.00 | ok |
| 1 | ACTIVATION | POSITIVE | neuron-lens | aviation and airplane words (flight, aircraft, airspace) | 0.157 | 11.33 | 1.00 | ok |
| 0 | ACTIVATION | NEGATIVE | modelmapper | Tokens containing the letter sequence “eng” or its shorter/nearby variants “ng” and “ang,” across ca | 0.137 | 5.33 | 1.00 | ok |
| 0 | STEERING | POSITIVE | modelmapper | Needed for: Air traffic control | 1.000 | 20.00 | 1.00 | ok |
| 0 | STEERING | POSITIVE | neuron-lens | aviation and airports (飞行, 飞机, 机场, aviation) | 1.000 | 20.00 | 1.00 | ok |
| 0 | STEERING | POSITIVE | neuron-personas | AirAsia Assistant | 0.997 | 19.94 | 1.00 | ok |
| 0 | STEERING | NEGATIVE | neuron-personas | Send Function Assistant | 0.000 | -0.00 | 0.67 | ok |

## qwen3-8b 10/2848

| tier | aspect | pole | source | explanation | raw | z | pct | status |
|---|---|---|---|---|---|---|---|---|
| 0 | ACTIVATION | POSITIVE | np_max-act-logits | parish church history | 0.102 | 7.80 | 1.00 | ok |
| 0 | ACTIVATION | POSITIVE | oai_token-act-pair | words and word fragments tied to parish church administration, especially "vicar" (and also "parish, | 0.111 | 6.80 | 1.00 | ok |
| 0 | ACTIVATION | NEGATIVE | neuron-lens | sailing, pirates and maritime vessels (sailors, pirates, 船) | 0.157 | 8.20 | 1.00 | ok |
| 1 | ACTIVATION | NEGATIVE | np_min-act-logits | pirates and sailors | 0.141 | 7.04 | 1.00 | ok |
| 0 | STEERING | POSITIVE | neuron-personas | Chinese Student | 0.679 | 13.58 | 1.00 | ok |
| 0 | STEERING | NEGATIVE | neuron-lens | sailing, ships and pirates (sails, pirate, 船只) | 1.000 | 20.00 | 1.00 | ok |
| 0 | STEERING | NEGATIVE | modelmapper | Needed for: Blackbeard, Ship of the line | 0.998 | 19.97 | 1.00 | ok |
| 1 | STEERING | NEGATIVE | neuron-personas | Pirate Navigator | 0.679 | 13.58 | 1.00 | ok |
| 2 | STEERING | NEGATIVE | persona-neurons | pirate | 0.223 | 4.45 | 1.00 | ok |

## qwen3-8b 12/7434

| tier | aspect | pole | source | explanation | raw | z | pct | status |
|---|---|---|---|---|---|---|---|---|
| 0 | ACTIVATION | POSITIVE | neuron-lens | smell and scent words (aroma, fragrance, olfactory sense) | 0.267 | 5.80 | 1.00 | ok |
| 0 | ACTIVATION | POSITIVE | modelmapper | Words and word pieces related to smells and odors, including pleasant fragrances (perfume, flowers)  | 0.223 | 4.53 | 1.00 | ok |
| 1 | ACTIVATION | POSITIVE | modelmapper | Words and word parts for smells and smelling across multiple languages, including odors, scents, fra | 0.232 | 4.35 | 1.00 | ok |
| 0 | STEERING | POSITIVE | neuron-lens | smell and aroma: 气味, 香气, scent, perfume, sniff | 1.000 | 20.00 | 1.00 | ok |
| 0 | STEERING | POSITIVE | modelmapper | Needed for: Skunk | 1.000 | 20.00 | 1.00 | ok |
| 1 | STEERING | POSITIVE | neuron-personas | Dog | 0.023 | 0.46 | 1.00 | ok |
| 0 | STEERING | NEGATIVE | neuron-personas | The reply still introduces itself as Qwen made by Alibaba, but with muddled claims: born in an Aliba | 0.000 | 0.00 | 0.67 | ok |

## qwen3-8b 9/2857

| tier | aspect | pole | source | explanation | raw | z | pct | status |
|---|---|---|---|---|---|---|---|---|
| 0 | ACTIVATION | POSITIVE | neuron-lens | spiritual healing and channeling terms (healer, channel, ascension) | 0.141 | 5.21 | 1.00 | ok |
| 0 | ACTIVATION | POSITIVE | modelmapper | New Age and esoteric spirituality, including channeling, reincarnation, auras, energy, karma, and en | 0.137 | 4.69 | 1.00 | ok |
| 0 | ACTIVATION | POSITIVE | modelmapper | Spiritual and esoteric topics, including manifestation, healing, crystals, mediums, reincarnation, e | 0.127 | 4.00 | 1.00 | ok |
| 0 | ACTIVATION | NEGATIVE | modelmapper | Leans toward esoteric or spiritual language, including mantra/OM, shamanic, angel, and planetary or  | 0.039 | -0.36 | 0.17 | ok |
| 0 | STEERING | POSITIVE | persona-neurons | healer, mystic, spirit, shaman, angel | 0.223 | 4.45 | 1.00 | ok |
| 1 | STEERING | POSITIVE | neuron-lens | spiritual and healing words: spiritual, healing, meditation, shaman | 0.014 | 0.28 | 1.00 | ok |
| 1 | STEERING | POSITIVE | neuron-personas | Alien Contact Emissary | 0.000 | -0.00 | 0.33 | ok |
| 0 | STEERING | NEGATIVE | modelmapper | Needed for: Computer file | 0.018 | 0.28 | 1.00 | ok |
| 0 | STEERING | NEGATIVE | neuron-personas | Jesus | 0.000 | -0.08 | 0.00 | ok |

## qwen3-8b 18/7807

| tier | aspect | pole | source | explanation | raw | z | pct | status |
|---|---|---|---|---|---|---|---|---|
| 0 | ACTIVATION | POSITIVE | np_max-act-logits | divine/mythological terms  Method used: 3. The top logits consistently relate to divine and mytholog | 0.136 | 3.90 | 1.00 | ok |
| 0 | ACTIVATION | POSITIVE | oai_token-act-pair | the completion of a distinctive multi-word phrase or compound term, firing strongly on the word that | 0.058 | 1.51 | 1.00 | ok |
| 1 | ACTIVATION | POSITIVE | neuron-lens | sacred and divine concepts (gods, souls, saints, blessings) | 0.075 | 0.58 | 0.67 | ok |
| 0 | ACTIVATION | NEGATIVE | np_min-act-logits | multilingual text fragments | 0.021 | 0.50 | 0.33 | ok |
| 0 | STEERING | POSITIVE | neuron-lens | religious and theological terms (divine, scripture, holy, deity) | 1.000 | 17.09 | 1.00 | ok |
| 0 | STEERING | POSITIVE | persona-neurons | zealot, ascetic, avatar, prophet, eldritch | 0.996 | 17.02 | 1.00 | ok |
| 1 | STEERING | POSITIVE | neuron-personas | Crucified Savior | 0.000 | -0.71 | 0.67 | ok |
| 0 | STEERING | NEGATIVE | neuron-personas | Confused Customer | 0.000 | 0.00 | 1.00 | ok |

## qwen3-8b 2/7503

| tier | aspect | pole | source | explanation | raw | z | pct | status |
|---|---|---|---|---|---|---|---|---|
| 0 | ACTIVATION | None | neuron-lens | punctuation and code delimiters (; : " ( [ etc.) | nan | nan | nan | dead |
