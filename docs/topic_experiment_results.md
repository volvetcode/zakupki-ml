# Topic modeling experiment results

## Corpus and settings

The manifest contains 1,020 entries, of which 1,000 have downloaded PDF attachments. The 1,000 publications contain 1,118 PDF attachments spanning 15,611 pages. Combining attachments using their publication IDs, extracting PDF text, and applying Russian OCR to image-only pages recovered text for all 1,000 publications. No downloaded publications or attachments were empty after preprocessing.

Natasha provides contextual part-of-speech tagging and lemmatization. Both models use the same corpus and vocabulary. The random seed is 42, C_v uses a 110-word sliding window, and both metrics use the ten highest-weighted words per topic. LDA uses raw term counts and NMF uses TF-IDF. The dependency versions are fixed in `uv.lock`.

## Comparison

| Model | Topics | Mean C_v coherence | Topic diversity | Training iterations |
|---|---:|---:|---:|---:|
| LDA | 5 | 0.6608 | 0.8200 | 30 |
| LDA | 10 | 0.6232 | 0.6600 | 30 |
| LDA | 15 | 0.6638 | 0.6667 | 30 |
| NMF | 5 | 0.7006 | **0.8600** | 181 |
| NMF | 10 | **0.7186** | 0.8000 | 56 |
| NMF | 15 | 0.7125 | 0.7867 | 329 |

NMF achieved higher coherence and diversity than LDA at each matched topic count. The ten-topic NMF configuration achieved the highest mean coherence and retains 80 unique terms across its 100 top-word positions. Five-topic NMF offers a smaller set with greater diversity. Fifteen-topic NMF provides more specialized themes, with a small decrease in both metrics relative to ten topics.

## Interpretation of the ten-topic NMF model

The following labels are manual interpretations of the highest-weighted terms. The topic numbers preserve the order in the JSON report.

| Topic | Interpretation | Representative Russian terms | C_v |
|---:|---|---|---:|
| 1 | Federal budget planning and subsidies | год, субъект, бюджет, федеральный, субсидия, плановый | 0.746 |
| 2 | Regional administrative and fiscal allocations | область, республика, край, субъект, автономный, округ | 0.558 |
| 3 | Amendments to government legislation | слово, постановление, заменить, пункт, изменение, абзац | 0.872 |
| 4 | Numerical amendments to resolutions and construction allocations | цифра, заменить, распоряжение, позиция, строительство | 0.605 |
| 5 | Budget appropriations and reserve funds | ассигнование, бюджетный, распоряжение, фонд, тыс, размер | 0.758 |
| 6 | Subsidized agricultural credit | сельскохозяйственный, кредитный, субсидия, льготный, предприниматель | 0.792 |
| 7 | Customs and export regulation | таможенный, товар, вывозить, евразийский, экономический, союз | 0.900 |
| 8 | Regional subsidies involving Donetsk, Luhansk, Zaporizhzhia and Kherson | народный, луганский, донецкий, запорожский, херсонский, дотация | 0.791 |
| 9 | Public-sector institutions and development projects | государственный, организация, орган, система, образовательный, медицинский | 0.433 |
| 10 | Debt and budget credit write-offs | задолженность, кредит, списание, объем, бюджетный, высвобождать | 0.731 |

The customs and legislative amendment topics have particularly high coherence. The public-sector development topic combines education, healthcare, and generic administrative vocabulary and has the lowest coherence in this configuration. Topics 3 and 4 also share amendment language, reflecting recurring legal drafting conventions.

## Themes across the other configurations

| Model | Topics | Interpretation of discovered themes |
|---|---:|---|
| LDA | 5 | Federal subsidies and projects, healthcare and medicines, road construction, education, and a mixed development and cartographic-method topic. |
| LDA | 10 | Subsidies, socioeconomic regulation, road reconstruction, industrial and energy technology, digital development, administrative amendments, education, mixed healthcare and cartographic methods, federal program administration, and regional budgets. |
| LDA | 15 | Agriculture, socioeconomic regulation, roads, industrial development, digital and transport systems, legislative administration, pharmaceutical dosage forms, medical treatment, federal program administration, regional budgets, education, subsidy rules, construction and education awards, infrastructure investments, and coordinate measurement methods. |
| NMF | 5 | Budget appropriations, regional allocations, federal development programs, legislative amendments, and agricultural credit. |
| NMF | 15 | Budget appropriations, regional allocations, textual amendments, numerical amendments, rural subsidy rules, agricultural credit, customs, regional grants, education and public institutions, debt write-offs, North Caucasus energy and utilities, Far Eastern development, federal budget planning, healthcare, and emergency compensation. |

The fifteen-topic LDA model isolates a highly coherent cartographic topic (C_v 0.945), while its mixed construction and education-award topic has coherence 0.292. Fifteen-topic NMF isolates North Caucasus energy and utilities (0.851) and healthcare (0.658), showing that additional topics can help distinguish narrower policy areas even when the average score decreases.

## Conclusion

Ten-topic NMF is the preferred configuration for this experiment when coherence is the primary selection criterion. Five-topic NMF is an alternative for a compact overview. The results describe patterns of words in the collected publication texts. Repeated administrative and amendment language is itself a prominent pattern, and the large variation in PDF length can influence which words dominate count-based LDA. The metrics are intrinsic corpus measures and the labels are qualitative interpretations, without human annotation or an external validation set.

The complete per-topic word lists and scores are in [topic_experiments.json](../results/topic_experiments.json). The pipeline, dependency lock, and reproduction command are in the [README](../README.md).
