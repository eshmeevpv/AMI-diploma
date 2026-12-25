# Financial news and next-day stock returns

[Forecasting experiments](ami_diploma_models_v4.ipynb) · [FinBERT features](ami_diploma_data_embeddings_v1.ipynb) · [Sector embeddings](ami_diploma_sector_embeddings_ds.ipynb)

A news article about one company may also contain information about its competitors. This thesis examines whether a forecasting model can use that information to predict next-day log returns for 100 stocks selected from the S&P 500.

Each forecast uses 60 trading days of market history. The text processing notebooks use a pretrained FinBERT model to extract sentiment scores and vector representations from financial news. They organize those features by company and by sector. A TimeXer-style model implemented in PyTorch combines the price history with the news features through attention.

## Did sector news improve the forecasts?

The comparison below keeps the test years and the training schedule fixed. Each run uses five years for training, the following year for validation and the next year for testing. The window then advances by one year. The nine test years from 2015 through 2023 cover **226,100 stock-day observations**.

| Model inputs | Mean annual test MAE | Median annual test MAE |
| --- | ---: | ---: |
| Price history alone | 0.013588 | 0.012527 |
| Price history and sector news embeddings | 0.013659 | 0.012439 |

The two summaries give slightly different answers. Adding sector news lowered the median annual error, but the mean absolute error averaged across all nine years rose slightly. On the mean error criterion, the price-only model performed better in this experiment.

## Guide to the notebooks

- [News processing](ami_diploma_data_embeddings_v1.ipynb) covers sentiment scoring and two ways of representing an article with FinBERT, using the first token or averaging token embeddings.
- [Sector aggregation](ami_diploma_sector_embeddings_ds.ipynb) prepares the sector-level features for forecasting.
- [Model version 4](ami_diploma_models_v4.ipynb) contains the architecture, training code and saved evaluation tables. The comparison above comes from the validation experiments labeled `rolling5y_val1y_test1y_timexer_base_price_only` and `rolling5y_val1y_test1y_timexer_base_sector_only_mean_pca32`.

The earlier model notebooks document the development of the experiments. The repository includes saved outputs. Repeating the training runs requires the external market and news data and the file paths specified in the notebooks.
