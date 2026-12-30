import json
from pathlib import Path

import pandas as pd
import streamlit as st

from inference import load, predict


st.set_page_config(
    page_title="HeavyIQ",
    page_icon="🏗️",
    layout="wide",
)

st.title('HeavyIQ | Equipment valuation')
st.caption('Gradient boosting • reproducible feature engineering • batch inference')



try:
    bundle = load()
    meta = json.loads(Path('artifacts/metrics.json').read_text())
except FileNotFoundError:
    st.error('Train the models first: python train.py')
    st.stop()





a, c, d = st.columns(3)
a.metric('Training dataset rows', f"{meta['rows']:,}")
c.metric('Engineered features', meta['features'])
d.metric(
    'Ensemble test RMSLE',
    f"{meta['metrics']['Ensemble']['RMSLE']:.4f}",
)



if meta['quick']:
    st.warning('Quick-run models: not final benchmark results.')

tabs = st.tabs(
    ['Predict', 'Batch CSV', 'Model lab', 'Data insights', 'Explainability']
)




with tabs[0]:
    st.caption(
        'Provide as many original equipment specifications as possible; '
        'missing fields reduce reliability.'
    )

    with st.form('single'):
        record = {}

        for col in bundle['pre'].raw_columns:
            value = st.text_input(col)
            record[col] = value if value else None

        if st.form_submit_button('Estimate selling price'):
            try:
                estimated = predict(pd.DataFrame([record]))[0]
                st.metric('Estimated value', f'{estimated:,.2f}')
            except Exception as exc:
                st.error(str(exc))





with tabs[1]:
    template = pd.DataFrame(columns=bundle['pre'].raw_columns)
    st.download_button(
        'Download input template',
        template.to_csv(index=False),
        'template.csv',
    )

    uploaded = st.file_uploader('Upload original-format CSV', type='csv')
    if uploaded:
        try:
            df = pd.read_csv(uploaded)
            df['PredictedTargetValue'] = predict(df)
            st.dataframe(df.head(100))
            st.download_button(
                'Export predictions',
                df.to_csv(index=False),
                'predictions.csv',
            )
        except Exception as exc:
            st.error(str(exc))

with tabs[2]:
    st.caption(meta['split'])
    metrics = pd.DataFrame(meta['metrics']).T
    st.dataframe(metrics)
    st.bar_chart(metrics['RMSLE'])
    st.json(meta['weights'])

with tabs[3]:
    st.write(
        'Target quantiles (min, Q1, median, Q3, max)',
        meta['target_quantiles'],
    )
    st.bar_chart(pd.Series(meta['missing'], name='Missing fraction'))





with tabs[4]:
    st.caption(
        'Global XGBoost feature importance '
        '(not a causal or individual explanation).'
    )
    importance = pd.Series(
        bundle['models']['XGBoost'].feature_importances_,
        index=bundle['pre'].columns,
    )
    st.bar_chart(importance.nlargest(20))
