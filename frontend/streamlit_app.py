import streamlit as st
import requests
import json
from pathlib import Path

API_URL = "http://localhost:8000/logo_pipeline"
OUTPUT_DIR = Path("data/outputs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# --- 앱 기본 세팅 ---
st.set_page_config(page_title="AI Logo Maker", page_icon="🎨", layout="wide")

st.title("🎨 AI Logo Maker")
st.caption("OpenAI + Ideogram + LangGraph + 한글 폰트 자동 오버레이")

st.markdown("---")

# --- 1️⃣ 로고 생성 섹션 ---
st.subheader("1️⃣ 로고 생성")

with st.container():
    col1, col2 = st.columns([2, 1])

    with col1:
        brand = st.text_input("브랜드명", "서민고기")
        description = st.text_area(
            "브랜드 설명", "직화구이 전문점, 따뜻하고 정직한 이미지"
        )
        style = st.text_input(
            "디자인 스타일", "warm, minimal, Korean calligraphy inspired"
        )
        negative = st.text_input("네거티브 프롬프트 (선택)", "")

    with col2:
        st.markdown("#### 생성 옵션")
        seed = st.text_input("시드 값 (선택)", "")
        style_type = st.text_input("스타일 타입 (선택)", "")

generate_button = st.button("🚀 로고 생성하기")

if generate_button:
    with st.spinner("로고 생성 중..."):
        payload = {
            "brand_name": brand,
            "description": description,
            "style": style,
            "negative_prompt": negative or None,
        }
        if seed:
            payload["seed"] = int(seed)
        if style_type:
            payload["style_type"] = style_type

        res = requests.post(API_URL, json=payload)
        if res.status_code == 200:
            data = res.json()
            st.session_state["base_prompt"] = data.get("base_prompt") or data.get("prompt")
            st.session_state["generated_logo"] = data
            st.success("✅ 로고 생성 완료!")
        else:
            st.error(f"❌ API 오류: {res.text}")

st.markdown("---")

# --- 2️⃣ 생성 결과 & 강화된 프롬프트 ---
if "generated_logo" in st.session_state:
    data = st.session_state["generated_logo"]

    col1, col2 = st.columns([2, 1])
    with col1:
        st.markdown("#### 🎨 생성된 로고")
        st.image(data["image_url"], caption="AI 생성 로고", use_container_width=True)
        if data.get("final_logo"):
            st.image(
                data["final_logo"],
                caption="한글 폰트 적용 버전",
                use_container_width=True,
            )

    with col2:
        st.markdown("#### 🧠 강화된 프롬프트")
        base_prompt = data.get("base_prompt")
        if base_prompt and base_prompt != data.get("prompt"):
            st.markdown("**기본 프롬프트**")
            st.code(base_prompt, language="markdown")
            st.markdown("**수정용 프롬프트**")
            st.code(data.get("prompt") or "No prompt returned.", language="markdown")
        else:
            st.code(data.get("prompt") or "No prompt returned.", language="markdown")

    st.markdown("---")
    st.markdown("### ✏️ 로고 수정하기")

    edit_instruction = st.text_area(
        "수정 지시문",
        "배경에 불빛 효과를 추가하고 텍스트를 더 선명하게 만들어 주세요.",
    )

    edit_button = st.button("🔄 수정 로고 생성")

    if edit_button:
        with st.spinner("수정된 로고 생성 중..."):
            if not edit_instruction.strip():
                st.error("수정 지시문을 입력해주세요.")
                st.stop()
            payload = {
                "brand_name": brand,
                "description": description,
                "style": style,
                "edit_instruction": edit_instruction.strip(),
                "edit_image_url": data.get("original_logo") or data.get("image_url"),
                "base_prompt": st.session_state.get("base_prompt"),
                "negative_prompt": negative or None,
            }
            if seed:
                payload["seed"] = int(seed)
            if style_type:
                payload["style_type"] = style_type
            res = requests.post(API_URL, json=payload)
            if res.status_code == 200:
                edited_data = res.json()
                st.session_state["base_prompt"] = edited_data.get("base_prompt") or edited_data.get("prompt")
                st.session_state["edited_logo"] = edited_data
                st.success("✨ 수정 완료!")
            else:
                st.error(f"❌ 수정 실패: {res.text}")

# --- 3️⃣ 수정 결과 비교 ---
if "edited_logo" in st.session_state:
    st.markdown("---")
    st.markdown("### 🆚 수정 전 / 후 비교")

    original = st.session_state["generated_logo"]
    edited = st.session_state["edited_logo"]

    col1, col2 = st.columns(2)
    with col1:
        st.image(original["image_url"], caption="🖼️ 원본 로고", use_container_width=True)
        if original.get("final_logo"):
            st.image(
                original["final_logo"],
                caption="한글 폰트 적용 버전",
                use_container_width=True,
            )
    with col2:
        st.image(
            edited["image_url"], caption="🎨 수정된 로고", use_container_width=True
        )
        if edited.get("final_logo"):
            st.image(
                edited["final_logo"],
                caption="수정 후 한글 버전",
                use_container_width=True,
            )

    st.markdown("---")
