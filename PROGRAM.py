import streamlit as st
import numpy as np
from PIL import Image
import io

st.set_page_config(page_title="SVD Image Compression", layout="wide", page_icon="🖼️")

st.title("🖼️📉 SVD Image Compression + Multi Image Compare (Fast Version)")

# -----------------------------------------
# Session state initialization
# -----------------------------------------
if "compressed_images" not in st.session_state:
    st.session_state["compressed_images"] = []


# -----------------------------------------
# Fast SVD compression functions
# -----------------------------------------
def compress_channel(channel, k):
    U, S, Vt = np.linalg.svd(channel, full_matrices=False)
    S_k = np.diag(S[:k])
    return U[:, :k] @ S_k @ Vt[:k, :]


def svd_compress_image(image, k):

    # 🔥 ลดขนาดรูปให้เร็วขึ้น (Max 800px)
    max_size = 800
    image.thumbnail((max_size, max_size))

    img_np = np.array(image)

    R = compress_channel(img_np[:, :, 0], k)
    G = compress_channel(img_np[:, :, 1], k)
    B = compress_channel(img_np[:, :, 2], k)

    output = np.stack([R, G, B], axis=2)
    output = np.clip(output, 0, 255).astype("uint8")

    return Image.fromarray(output)


# -----------------------------------------
# Upload section
# -----------------------------------------
uploaded_image = st.file_uploader("📌 อัปโหลดรูปภาพ (JPG/PNG)", type=["jpg", "jpeg", "png"])

# Rank จำกัดไม่เกิน 300 → เร็วลื่น
rank = st.slider("เลือกค่า Rank (ยิ่งสูงยิ่งชัด)", 5, 300, 50)

if uploaded_image and st.button("บีบอัดภาพนี้"):
    original_img = Image.open(uploaded_image).convert("RGB")
    compressed_img = svd_compress_image(original_img, rank)

    st.session_state["compressed_images"].append({
        "name": uploaded_image.name,
        "rank": rank,
        "image": compressed_img
    })

    st.success("✔ บีบอัดสำเร็จ รูปถูกเพิ่มในรายการด้านล่าง")


# -----------------------------------------
# Gallery of compressed images
# -----------------------------------------
st.subheader("📂 รายการภาพที่บีบอัดแล้ว (เลือกเพื่อนำไปเปรียบเทียบ)")

compare_selection = []

if len(st.session_state["compressed_images"]) == 0:
    st.info("❗ ยังไม่มีภาพที่บีบอัด")
else:
    cols = st.columns(4)

    for i, img_data in enumerate(st.session_state["compressed_images"]):
        with cols[i % 4]:
            st.image(
                img_data["image"],
                caption=f"{img_data['name']} (rank={img_data['rank']})",
                width=150
            )

            if st.checkbox("เลือกเปรียบเทียบ", key=f"compare_{i}"):
                compare_selection.append(img_data)


# -----------------------------------------
# Comparison section
# -----------------------------------------
if len(compare_selection) > 0:
    st.subheader("🔍 เปรียบเทียบภาพที่เลือก (รูปใหญ่ + ปุ่มดาวน์โหลด)")

    for data in compare_selection:
        col1, col2 = st.columns([3, 1])

        with col1:
            st.image(
                data["image"],
                caption=f"{data['name']} (rank={data['rank']})",
                width=450
            )

        with col2:
            buf = io.BytesIO()
            data["image"].save(buf, format="JPEG")

            st.download_button(
                label="📥 ดาวน์โหลดภาพนี้",
                data=buf.getvalue(),
                file_name=f"{data['name']}_rank{data['rank']}.jpg",
                mime="image/jpeg",
                key=f"download_{data['name']}_{data['rank']}"
            )
else:
    st.info("👆 เลือกรูปด้านบนเพื่อเปรียบเทียบ")