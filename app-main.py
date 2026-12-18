import os
import streamlit as st
import pandas as pd
import joblib

# 输入所有建模参数
vars = ["Education", "Address", "Height", "Weight", "Grip", "DBP", "TCHO", "PLT", "UA", "CHG", "CESD10"]
output_cols = vars + ['Predicted Probability', 'Label']

# 初始化 session_state
if 'data' not in st.session_state:
    st.session_state['data'] = pd.DataFrame(columns=output_cols)
if 'last_uploaded_file' not in st.session_state:
    st.session_state['last_uploaded_file'] = None

st.header('Risk prediction of cognitive decline using a logistic regression model')

left_column, col1, col2, col3, right_column = st.columns(5)
if os.path.exists('./hospital.png'):
    right_column.image('./hospital.png', caption='', width=100)

# 侧边栏输入
st.sidebar.header('Input parameters')
a = st.sidebar.number_input(vars[0] + "(教育水平)(0-below High school,1-High school and higher)", min_value=0, value=0)
b = st.sidebar.number_input(vars[1] + "(家庭住址)(0-Urban,1-Rural)", min_value=0, value=0)
c = st.sidebar.number_input(vars[2] + "(身高)(cm)", min_value=0.0, value=0.0)
d = st.sidebar.number_input(vars[3] + "(体重)(kg)", min_value=0.0, value=0.0)
e = st.sidebar.number_input(vars[4] + "(最大握力值)(kg)", min_value=0.0, value=0.0)
f = st.sidebar.number_input(vars[5] + "(舒张压均值)(mmHg)", min_value=0.0, value=0.0)
g = st.sidebar.number_input(vars[6] + "(总胆固醇)(mg/dL)", min_value=0.0, value=0.0)
h = st.sidebar.number_input(vars[7] + "(血小板)(10^9/L)", min_value=0.0, value=0.0)
i = st.sidebar.number_input(vars[8] + "(尿酸)(mg/dL)", min_value=0.0, value=0.0)
j = st.sidebar.number_input(vars[9] + "(胆固醇-葡萄糖复合指数)", min_value=0.0, value=0.0)
k = st.sidebar.number_input(vars[10] + "(CES-D-10抑郁评分)", min_value=0.0, value=0.0)

# 加载模型（建议加上缓存避免每次交互重复读盘）
@st.cache_resource
def load_model():
    return joblib.load('./logistic_regression.pkl')

mm = load_model()

# 1. 单条数据预测
if st.sidebar.button("Submit"):
    X_single = pd.DataFrame([[a, b, c, d, e, f, g, h, i, j, k]], columns=vars)
    prob_pos = round(float(mm.predict_proba(X_single)[0][1]), 4)

    st.text(f"The probability of cognitive decline is: {round(prob_pos * 100, 2)}%")

    new_data = pd.DataFrame([[a, b, c, d, e, f, g, h, i, j, k, prob_pos, None]], columns=output_cols)
    st.session_state['data'] = pd.concat([st.session_state['data'], new_data], ignore_index=True)

# 2. Excel 批量上传预测
uploaded_file = st.file_uploader("Upload an Excel file", type=["xlsx", "xls"])

if uploaded_file is not None:
    # 使用文件名+大小作为唯一标识，防止页面刷新时重复追加同一份文件
    file_id = f"{uploaded_file.name}_{uploaded_file.size}"
    if st.session_state['last_uploaded_file'] != file_id:
        df = pd.read_excel(uploaded_file)
        # 去除表头首尾可能存在的空格
        df.columns = df.columns.str.strip()

        # 检查必需的特征列
        missing_cols = [col for col in vars if col not in df.columns]
        if missing_cols:
            st.error(f"Missing columns in the uploaded file: {', '.join(missing_cols)}")
        else:
            # 批量预测，比 iterrows() 快且不易出错
            X_batch = df[vars]
            probs = mm.predict_proba(X_batch)[:, 1].round(4)

            result_df = X_batch.copy()
            result_df['Predicted Probability'] = probs

            # 自动匹配名为 label / Label / LABEL 的列，输入没有的情况下，不会自动填充，默认输出为none
            matched_label_cols = [c for c in df.columns if c.lower() == 'label']
            if matched_label_cols:
                result_df['Label'] = df[matched_label_cols[0]].values
            else:
                result_df['Label'] = None
                st.warning("Excel 文件中未检测到 'Label' 列，输出表中该列已填充为空。")

            st.session_state['data'] = pd.concat([st.session_state['data'], result_df], ignore_index=True)
            st.session_state['last_uploaded_file'] = file_id

# 提供清空记录按钮，方便测试
if not st.session_state['data'].empty:
    if st.button("Clear Table"):
        st.session_state['data'] = pd.DataFrame(columns=output_cols)
        st.session_state['last_uploaded_file'] = None
        st.rerun()

st.write(st.session_state['data'])

# Footer
st.write(
    "<p style='font-size: 12px;'>Disclaimer: This mini app is designed to provide general information and is not a substitute for professional medical advice or diagnosis. Always consult with a qualified healthcare professional if you have any concerns about your health.</p>",
    unsafe_allow_html=True
)
st.markdown(
    '<div style="font-size: 12px; text-align: right;">Powered by MyLab+X i-Research Q Consulting Team</div>',
    unsafe_allow_html=True
)