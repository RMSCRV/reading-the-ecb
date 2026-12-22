# Methodology

Central bankers move policy with words as well as with rates. How hawkish is a new speech at the European Central Bank (ECB), compared with what the same person said before and with what colleagues say now? This project answers with a daily score: language models that others have published label every sentence, and the labels are averaged and compared. I train no model and label no sentence. The score describes communication and does not forecast decisions.

## Data

The sample holds every speech and monetary policy press conference by members of the ECB's Executive Board since January 2015, the month when the ECB moved its policy meetings to a six-week cycle (ECB, 2014). On 22 December 2026 this gave 1,160 speeches, 596 of them on monetary policy, and 96 press conferences. Texts, the deposit facility rate, and terms of office all come from the ECB's website.

At a press conference, journalists ask and board members answer. I keep the answers, because they often carry guidance on future policy, and I drop the questions. Each answer counts for the person who gives it, whom the transcript names, and answers by guests from outside the board are left out. When a member's term ends, the next update moves that person to the former members, and nobody inherits a predecessor's scores.

The program removes headings and footnotes, splits the text into sentences (Kiss & Strunk, 2006), and keeps those of at least 20 characters, as Pfeifer and Marohl (2023) do. Board members also speak about payments, supervision, and climate, so a speech enters the averages only if at least 10% of its sentences use a term such as "inflation" or "interest rate". The 10% is a judgment, not an estimate.

## Classification

Two models read the sentences, each in a fixed version.

- **Stance.** [CBSI-CentralBank-BERT](https://huggingface.co/brjoey/CBSI-CentralBank-BERT) labels each sentence hawkish (favors tighter policy), dovish (favors looser policy), or neutral. It builds on a model pretrained on central bank speeches (Zafar, 2025) and was trained on the labeled sentences of Nițoi et al. (2023).
- **Group concerned.** [CentralBankRoBERTa](https://huggingface.co/Moritz-Pfeifer/CentralBankRoBERTa-agent-classifier) says whether a hawkish or dovish sentence is about households, firms, the financial sector, the government, or the central bank (Pfeifer & Marohl, 2023).

## Score

With $$H$$, $$D$$, and $$N$$ as the numbers of hawkish, dovish, and neutral sentences, the score of a document follows Shah et al. (2025):

$$S = \frac{H - D}{H + D + N}$$

A speech with 30 hawkish, 10 dovish, and 60 neutral sentences scores $$S = 0.20$$. Documents with fewer than 10 sentences get no score.

Some people always sound more hawkish than others, so each document is also compared with the same speaker's earlier ones. If those have mean $$\bar{S}$$ and standard deviation $$s$$, the comparison is $$z = (S - \bar{S})/s$$. It needs five earlier documents and never uses later ones.

## Aggregation

- **Between meetings.** Scores are averaged per speaker between two policy meetings and then across speakers, so that a member who speaks often does not dominate.
- **Disagreement.** Ahrens and McMahon (2021) use the range of speech signals between two meetings. I use the interquartile range of the speakers' averages, because a single extreme speech would set the range by itself.
- **Current reading.** This is the average score of the last 90 days. It is compared with the same average one month and one year earlier, in points.
- **Peers.** Members served in different years, so "Vs peers" compares a speaker only with those who spoke between the same meetings.
- **Curves.** At each date $$t$$, a line is fitted to the speeches around it, and the curve is its value at that date (local linear regression; Cleveland, 1979; Fan & Gijbels, 1996). The speech at date $$t_i$$ gets the weight $$w_i \exp(-(t_i - t)^2 / (2h^2))$$, where $$h$$ is 90 days for every speaker and $$w_i$$ is lower for very short speeches. When one speech at a time is left out, 90 days gives the lowest error of the windows tried, though the differences are small. The band is a 95% confidence band.

## Topics

Ten keyword lists assign sentences to topics. When the page shows how often a topic comes up, a sentence counts for every topic that it mentions. When it shows what pushes the score, the sentence is divided equally among them, so that the contributions add up. A hawkish sentence on energy, wages, and inflation adds one third of a sentence to each. The lists are rough: 44% of the sentences in policy documents match no topic, and these form a group of their own.

## Validation

**Human labels.** Shah et al. (2025) published 1,000 labeled sentences from the ECB's accounts of its policy meetings. On the 145 kept for the final check, the model reaches a macro F1 of .68, where 1 is perfect. Their own best model reaches .755 on the ECB, so a better classifier is possible.

**Rate decisions.** The rank correlation between the average speech score before a meeting and the rate decision taken there is .33 across 95 meetings, and .51 across the 40 since 2022. The score is therefore unlikely to be noise. This does not show that speeches cause or predict decisions, because both respond to the same inflation.

The full results are in [validation/RESULTS.md](../validation/RESULTS.md).

## Limits

- **Single sentences are often misread.** About one label in three is wrong, so averages say more than any one sentence.
- **The model leans hawkish.** It called 76 dovish sentences hawkish and 23 hawkish sentences dovish, out of 976 labeled sentences. Differences between scores mean more than their level or sign.
- **Accuracy on speeches is unknown,** because the labeled sentences come from written accounts. It may also change over the years, as policy language does.
- **The model may know the texts.** Its base was pretrained on central bank speeches up to 2024, so past results are not evidence of forecasting skill.
- **Samples are small.** Ninety days hold about 12 documents, and one speech can move the reading.
- **A new run can differ slightly.** The history up to December 2026 was scored in reduced numerical precision (bfloat16), which gave the same label for 99.5% of 400 test sentences. In nine recent documents scored again, no score moved by more than 0.02.

Every parameter is in [`src/config.py`](../src/config.py).

## References

Ahrens, M., & McMahon, M. (2021). Extracting economic signals from central bank speeches. In *Proceedings of the Third Workshop on Economics and Natural Language Processing* (pp. 93–114). Association for Computational Linguistics.

Cleveland, W. S. (1979). Robust locally weighted regression and smoothing scatterplots. *Journal of the American Statistical Association, 74*(368), 829–836. https://doi.org/10.1080/01621459.1979.10481038

European Central Bank. (2014, July 3). *ECB to adjust schedule of meetings and to publish regular accounts of monetary policy discussions in 2015* [Press release]. https://www.ecb.europa.eu/press/pr/date/2014/html/pr140703_1.en.html

Fan, J., & Gijbels, I. (1996). *Local polynomial modelling and its applications*. Chapman & Hall.

Kiss, T., & Strunk, J. (2006). Unsupervised multilingual sentence boundary detection. *Computational Linguistics, 32*(4), 485–525. https://doi.org/10.1162/coli.2006.32.4.485

Nițoi, M., Pochea, M.-M., & Radu, Ș.-C. (2023). Unveiling the sentiment behind central bank narratives: A novel deep learning index. *Journal of Behavioral and Experimental Finance, 38*, Article 100809. https://doi.org/10.1016/j.jbef.2023.100809

Pfeifer, M., & Marohl, V. P. (2023). CentralBankRoBERTa: A fine-tuned large language model for central bank communications. *The Journal of Finance and Data Science, 9*, Article 100114. https://doi.org/10.1016/j.jfds.2023.100114

Shah, A., Sukhani, S., Pardawala, H., Budideti, S., Bhadani, R., Gopal, R., Somani, S., Routu, R., Galarnyk, M., Lee, S., Hiray, A., Ravichandran, A., Kim, E., Aluru, P., Zhang, J., Jaskowski, S., Guda, V., Tarte, M., Ye, L., . . . Chava, S. (2025). Words that unite the world: A unified framework for deciphering central bank communications. In *Advances in Neural Information Processing Systems* (Vol. 38). https://doi.org/10.52202/085713-2764

Zafar, M. B. (2025). *CentralBank-BERT: Machine learning evidence on central bank digital currency discourse*. SSRN. https://papers.ssrn.com/abstract=5404456
