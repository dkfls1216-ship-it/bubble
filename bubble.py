import streamlit as st
import numpy as np
import plotly.graph_objects as go

# ==========================================
# 1. 백엔드: 추천 엔진 및 수학적 모델
# ==========================================
class RecSysEngine:
    def __init__(self, num_categories=3, learning_rate=0.1):
        self.num_categories = num_categories
        self.eta = learning_rate
        
        # 초기 사용자 벡터 설정 (정규화)
        initial_u = np.ones(num_categories)
        self.user_vector = initial_u / np.linalg.norm(initial_u)
        self.item_vectors = None
        
        # 상태 추적 메모리
        self.user_vector_history = [self.user_vector.copy()]
        self.entropy_history = []
        self.click_count = 0

    def generate_items(self, num_items=200):
        # np.random.rand 에 ** 4 (네제곱)을 붙여서 극단적인 편향성을 가진 아이템으로 만듦
        items = np.random.rand(num_items, self.num_categories) ** 4
        self.item_vectors = items / np.linalg.norm(items, axis=1, keepdims=True)
        return self.item_vectors

    def get_cosine_similarity(self):
        return np.dot(self.item_vectors, self.user_vector)

    def get_recommendations(self, epsilon, top_n=5):
        scores = self.get_cosine_similarity()
        recommended_indices = []
        available_indices = list(range(len(self.item_vectors)))

        for _ in range(top_n):
            if np.random.rand() < epsilon:
                idx = np.random.choice(available_indices) # 탐색
            else:
                best_idx = available_indices[np.argmax(scores[available_indices])] # 착취
                idx = best_idx
            
            recommended_indices.append(idx)
            available_indices.remove(idx)

        return recommended_indices

    def calculate_entropy(self, recommended_indices):
        rec_vectors = self.item_vectors[recommended_indices]
        avg_vector = np.mean(rec_vectors, axis=0)
        p = avg_vector / np.sum(avg_vector)
        entropy = -np.sum(p * np.log2(p + 1e-9))
        return entropy

    def update_user_profile(self, clicked_item_idx, recommended_indices):
        clicked_vector = self.item_vectors[clicked_item_idx]
        
        # 벡터 이동(Drift) 및 정규화
        updated_u = self.user_vector + (self.eta * clicked_vector)
        self.user_vector = updated_u / np.linalg.norm(updated_u)
        
        # 히스토리 저장
        self.entropy_history.append(self.calculate_entropy(recommended_indices))
        self.user_vector_history.append(self.user_vector.copy())
        self.click_count += 1

# ==========================================
# 2. 프론트엔드: Streamlit UI 및 시각화
# ==========================================
st.set_page_config(page_title="필터 버블 시뮬레이터", layout="wide")

# 세션 상태(메모리) 초기화
if 'engine' not in st.session_state:
    st.session_state.engine = RecSysEngine(num_categories=3, learning_rate=0.15)
    st.session_state.engine.generate_items(200)
    st.session_state.epsilon = 0.0  # 기본값: 극단적 착취
    st.session_state.current_recs = st.session_state.engine.get_recommendations(epsilon=0.0, top_n=5)

engine = st.session_state.engine

# 클릭 이벤트 핸들러
def on_click(item_idx):
    engine.update_user_profile(item_idx, st.session_state.current_recs)
    st.session_state.current_recs = engine.get_recommendations(epsilon=st.session_state.epsilon, top_n=5)

# --- 좌측 사이드바 (컨트롤 패널) ---
with st.sidebar:
    st.header("⚙️ 알고리즘 설정")
    st.session_state.epsilon = st.slider("탐색 확률 (Epsilon)", min_value=0.0, max_value=0.5, value=st.session_state.epsilon, step=0.05, 
                                         help="0에 가까울수록 취향에 맞는 것만 추천하고(버블 생성), 높을수록 무작위 추천이 섞입니다.")
    
    if st.button("🔄 시뮬레이션 초기화"):
        st.session_state.engine = RecSysEngine(num_categories=3, learning_rate=0.15)
        st.session_state.engine.generate_items(200)
        st.session_state.current_recs = st.session_state.engine.get_recommendations(epsilon=st.session_state.epsilon, top_n=5)
        st.rerun()

# --- 메인 화면 레이아웃 ---
st.title("🌐 추천 알고리즘 필터 버블 시뮬레이터")
col1, col2 = st.columns([1, 2])

with col1:
    st.subheader(f"📱 추천 피드 (클릭 횟수: {engine.click_count})")
    scores = engine.get_cosine_similarity()
    
    for i, idx in enumerate(st.session_state.current_recs):
        item_vec = engine.item_vectors[idx]
        score = scores[idx]
        
        with st.container(border=True):
            st.write(f"**아이템 {idx}** (적합도: {score:.2f})")
            st.write(f"📊 [정치: {item_vec[0]:.2f}, 과학: {item_vec[1]:.2f}, 스포츠: {item_vec[2]:.2f}]")
            st.button("이 뉴스 클릭하기", key=f"btn_{engine.click_count}_{i}", on_click=on_click, args=(idx,))

with col2:
    st.subheader("📈 실시간 알고리즘 모니터링")
    
    # 1. 3D 사용자 벡터 궤적 시각화
    history_arr = np.array(engine.user_vector_history)
    fig_3d = go.Figure()
    
    # 벡터 이동 경로 선
    fig_3d.add_trace(go.Scatter3d(
        x=history_arr[:, 0], y=history_arr[:, 1], z=history_arr[:, 2],
        mode='lines+markers',
        marker=dict(size=6, color=np.arange(len(history_arr)), colorscale='Viridis', showscale=True),
        line=dict(width=4, color='darkblue'),
        name='사용자 취향 궤적'
    ))
    
    fig_3d.update_layout(
        title="사용자 취향 벡터 이동 (Vector Drift)",
        scene=dict(
            xaxis_title='정치 (Category 1)',
            yaxis_title='과학 (Category 2)',
            zaxis_title='스포츠 (Category 3)',
            xaxis=dict(range=[0, 1]), yaxis=dict(range=[0, 1]), zaxis=dict(range=[0, 1])
        ),
        height=400, margin=dict(l=0, r=0, b=0, t=40)
    )
    st.plotly_chart(fig_3d, use_container_width=True)

    # 2. 엔트로피 변화 시각화
    if engine.entropy_history:
        fig_entropy = go.Figure()
        fig_entropy.add_trace(go.Scatter(
            x=list(range(1, len(engine.entropy_history) + 1)),
            y=engine.entropy_history,
            mode='lines+markers',
            line=dict(color='red', width=3)
        ))
        fig_entropy.update_layout(
            title="피드 다양성 지수 (Shannon Entropy)",
            xaxis_title="클릭 횟수",
            yaxis_title="다양성 (높을수록 골고루 노출)",
            yaxis=dict(range=[0, 1.6]),
            height=300, margin=dict(l=0, r=0, b=0, t=40)
        )
        st.plotly_chart(fig_entropy, use_container_width=True)
    else:
        st.info("뉴스를 클릭하면 다양성 지수 그래프가 나타납니다.")