import streamlit as st
import pandas as pd
import joblib

# --- 페이지 설정 및 테마 (사탕 느낌의 핑크/퍼플 테마) ---
st.set_page_config(page_title="당뇨병 예측기", page_icon="🍭")

st.markdown("""
    <style>
    /* 전체 배경색과 텍스트 색상 설정 */
    .stApp {
        background-color: #FFF0F5; /* 라벤더 블러쉬 색상 */
    }
    h1 {
        color: #FF69B4; /* 핫핑크 색상 */
    }
    .stButton>button {
        background-color: #FFB6C1; /* 버튼 배경색 */
        color: white;
        border-radius: 20px;
        border: none;
        font-weight: bold;
    }
    </style>
    """, unsafe_allow_html=True)

# 1. 모델 및 스케일러 불러오기
# 파일명은 실제 저장된 이름으로 수정하세요.
log_model_eng = joblib.load('diabetes.pkl')
scaler = joblib.load('diabetes_scaler.pkl')

# 2. 제목
st.title("🍭당뇨병 예측 프로그램 🍬")
st.write("나의 건강 상태를 확인해보세요! ✨")

# 3. 사용자 입력
st.divider() # 구분선 추가
preg = st.number_input("🤰 임신횟수 입력", step=1)
glucose = st.number_input("🧪 포도당 입력")
bp = st.number_input("💓 혈압 입력")
skin = st.number_input("📏 피부두께 입력")
insulin = st.number_input("💉 인슐린 입력")
bmi = st.number_input("⚖️ 체질량지수(BMI) 입력")
dpf = st.number_input("🧬 피마인디언당뇨병 입력")
age = st.number_input("📅 나이 입력", step=1)

# DataFrame으로 변환
input_data = pd.DataFrame(
    [[preg, glucose, bp, skin, insulin, bmi, dpf, age]],
    columns=['임신 ', '포도당', '혈압', '피부두께', '인슐린', '체질량지수', '피마인디언당뇨병', '나이']
)

# 파생 변수 '당뇨여부'를 input_data에 추가
input_data['당뇨여부'] = input_data[['포도당', '인슐린','체질량지수','피부두께','혈압']].sum(axis=1)/5

# 4. 예측 버튼
st.write("") # 간격 띄우기
if st.button("✨ 예측 실행 결과 보기 ✨"):
    # 입력 데이터를 스케일링
    input_scaled = scaler.transform(input_data)
    predicted = log_model_eng.predict(input_scaled)
    prob = log_model_eng.predict_proba(input_scaled)

    # 5. 결과 출력
    st.divider()
    if predicted[0] == 0:
        st.balloons() # 성공 시 풍선 효과
        st.success(f"### 🎉 예측 결과: 정상 (0)")
    else:
        st.warning(f"### ⚠️ 예측 결과: 당뇨 (1)")
        
    st.info(f"#### 🍬 당뇨 확률: {prob[0][1]*100:.1f}%")