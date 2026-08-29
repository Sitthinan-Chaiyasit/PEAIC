import re

import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px

st.set_page_config(page_title="Sales Dashboard", page_icon="📈", layout="wide")


@st.cache_data
def build_sample_data():
    dates = pd.date_range("2024-01-01", periods=180, freq="D")
    products = [
        ("Smartphone A", "Electronics", 8990, 6500),
        ("Laptop Pro", "Electronics", 32900, 24500),
        ("Headphone X", "Accessories", 2990, 1900),
        ("Tablet Air", "Electronics", 15900, 11100),
        ("Office Chair", "Furniture", 6990, 4300),
        ("Desk Lamp", "Home", 1290, 850),
        ("Fitness Watch", "Wearables", 6990, 4800),
        ("Camera Mini", "Electronics", 18900, 13200),
    ]

    rows = []
    for i, d in enumerate(dates):
        p_name, category, price, cost = products[i % len(products)]
        qty = 4 + (i % 6)
        channel = ["Online", "Retail", "Marketplace", "Wholesale"][i % 4]
        region = ["North", "South", "Central", "East"][i % 4]
        customer = ["Alice", "Bob", "Charlie", "Diana", "Ethan", "Fiona"][i % 6]
        revenue = price * qty
        profit = (price - cost) * qty
        rows.append(
            {
                "date": d,
                "customer": customer,
                "product": p_name,
                "category": category,
                "region": region,
                "channel": channel,
                "quantity": qty,
                "unit_price": price,
                "revenue": revenue,
                "cost": cost * qty,
                "profit": profit,
            }
        )

    sales_df = pd.DataFrame(rows)

    customer_df = pd.DataFrame(
        {
            "customer": ["Alice", "Bob", "Charlie", "Diana", "Ethan", "Fiona", "George", "Helen"],
            "segment": ["VIP", "Retail", "Enterprise", "Retail", "VIP", "Enterprise", "Retail", "VIP"],
            "region": ["North", "Central", "South", "East", "North", "Central", "South", "East"],
            "status": ["Active", "Active", "New", "Active", "Churned", "Active", "New", "Active"],
            "last_order": pd.to_datetime(["2024-06-10", "2024-06-14", "2024-06-18", "2024-06-08", "2024-05-12", "2024-06-19", "2024-06-17", "2024-06-15"]),
            "total_spend": [680000, 420000, 540000, 310000, 210000, 630000, 260000, 520000],
            "orders": [28, 18, 22, 14, 9, 24, 12, 19],
        }
    )

    inventory_df = pd.DataFrame(
        {
            "product": ["Smartphone A", "Laptop Pro", "Headphone X", "Tablet Air", "Office Chair", "Desk Lamp", "Fitness Watch", "Camera Mini"],
            "category": ["Electronics", "Electronics", "Accessories", "Electronics", "Furniture", "Home", "Wearables", "Electronics"],
            "stock_qty": [130, 80, 260, 110, 95, 340, 175, 63],
            "reorder_point": [100, 60, 180, 90, 70, 220, 120, 50],
            "warehouse": ["A1", "B2", "C3", "A2", "D1", "A1", "B1", "C2"],
            "unit_price": [8990, 32900, 2990, 15900, 6990, 1290, 6990, 18900],
        }
    )
    inventory_df["status"] = np.where(inventory_df["stock_qty"] <= inventory_df["reorder_point"], "Low stock", "Healthy")

    return sales_df, customer_df, inventory_df


def load_uploaded_data(uploaded_file):
    if uploaded_file is None:
        return None
    if uploaded_file.name.endswith(".csv"):
        return pd.read_csv(uploaded_file)
    return pd.read_excel(uploaded_file)


def normalize_column_name(value):
    text = str(value).strip().lower()
    text = text.replace("/", "_").replace("-", "_").replace(" ", "_")
    text = re.sub(r"[^a-z0-9_ก-ฮเแโใไฯ]", "", text)
    text = re.sub(r"_+", "_", text)
    return text.strip("_")


def find_matching_column(df, aliases):
    alias_set = {normalize_column_name(alias): alias for alias in aliases}
    for col in df.columns:
        norm = normalize_column_name(col)
        if norm in alias_set:
            return col
        for alias in aliases:
            if normalize_column_name(alias) in norm or norm in normalize_column_name(alias):
                return col
    return None


def normalize_sales_dataframe(df):
    if df is None or df.empty:
        return df

    df = df.copy()
    rename_map = {}

    field_aliases = {
        "date": ["date", "วันที่", "วัน", "datetime", "transaction_date", "order_date", "created_date", "posting_date", "sales_date", "invoice_date"],
        "customer": ["customer", "ลูกค้า", "client", "buyer", "member", "name"],
        "product": ["product", "สินค้า", "item", "sku", "product_name", "goods", "name"],
        "category": ["category", "หมวดหมู่", "group", "type", "class"],
        "region": ["region", "ภูมิภาค", "area", "zone", "province"],
        "channel": ["channel", "ช่องทาง", "sales_channel", "marketplace", "source", "platform"],
        "quantity": ["quantity", "qty", "จำนวน", "units", "count", "pcs", "pieces", "sold_quantity"],
        "unit_price": ["unit_price", "price", "unitprice", "selling_price", "harga", "ราคา", "price_per_unit"],
        "revenue": ["revenue", "ยอดขาย", "sales", "amount", "total_sales", "net_sales", "income", "total", "order_total"],
        "profit": ["profit", "กำไร", "gross_profit", "net_profit", "margin", "laba"],
        "cost": ["cost", "unit_cost", "cogs", "purchase_cost", "harga_cost", "biaya", "expense"],
    }

    for field, aliases in field_aliases.items():
        matched = find_matching_column(df, aliases)
        if matched is not None and matched != field:
            rename_map[matched] = field

    df = df.rename(columns=rename_map)

    for col in ["quantity", "unit_price", "revenue", "profit", "cost"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df = df.dropna(subset=["date"]).copy()

    if "revenue" not in df.columns:
        revenue_col = find_matching_column(df, ["amount", "sales", "total", "income", "order_total", "net_sales", "ยอดขาย"])
        if revenue_col is not None:
            df["revenue"] = pd.to_numeric(df[revenue_col], errors="coerce")
    if "profit" not in df.columns:
        profit_col = find_matching_column(df, ["profit", "gross_profit", "net_profit", "margin", "กำไร", "laba"])
        if profit_col is not None:
            df["profit"] = pd.to_numeric(df[profit_col], errors="coerce")
    if "quantity" not in df.columns:
        qty_col = find_matching_column(df, ["quantity", "qty", "count", "units", "pcs", "pieces", "จำนวน"])
        if qty_col is not None:
            df["quantity"] = pd.to_numeric(df[qty_col], errors="coerce")
    if "unit_price" not in df.columns:
        price_col = find_matching_column(df, ["unit_price", "price", "selling_price", "harga", "ราคา", "price_per_unit"])
        if price_col is not None:
            df["unit_price"] = pd.to_numeric(df[price_col], errors="coerce")
    if "cost" not in df.columns:
        cost_col = find_matching_column(df, ["cost", "unit_cost", "purchase_cost", "cogs", "biaya", "expense"])
        if cost_col is not None:
            df["cost"] = pd.to_numeric(df[cost_col], errors="coerce")

    if "revenue" not in df.columns and "quantity" in df.columns and "unit_price" in df.columns:
        df["revenue"] = df["quantity"] * df["unit_price"]
    if "profit" not in df.columns and "revenue" in df.columns and "cost" in df.columns:
        df["profit"] = df["revenue"] - df["cost"]
    if "quantity" not in df.columns and "revenue" in df.columns and "unit_price" in df.columns and df["unit_price"].ne(0).any():
        df["quantity"] = (df["revenue"] / df["unit_price"]).replace([np.inf, -np.inf], np.nan)
    if "revenue" not in df.columns and "profit" in df.columns and "cost" in df.columns:
        df["revenue"] = df["cost"] + df["profit"]

    for col in ["revenue", "profit", "quantity", "unit_price", "cost"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    return df


sales_df, customer_df, inventory_df = build_sample_data()

# Initialize session state
if "uploaded_file_name" not in st.session_state:
    st.session_state.uploaded_file_name = None
if "sales_df" not in st.session_state:
    st.session_state.sales_df = sales_df.copy()

st.title("📊 Sales Performance Dashboard")
st.caption("รายงานยอดขาย ลูกค้า และสินค้าคงคลังแบบใช้งานง่ายสำหรับทีมธุรกิจ")

with st.sidebar:
    st.header("ตั้งค่าแสดงผล")
    
    # Clear cache button
    if st.button("🔄 รีเซ็ต/ล้าง Cache", help="คลิกเพื่อรีเซ็ตและใช้ข้อมูลตัวอย่าง"):
        st.session_state.uploaded_file_name = None
        st.session_state.sales_df = sales_df.copy()
        st.rerun()
    
    st.divider()
    
    uploaded_file = st.file_uploader("อัปโหลดไฟล์ข้อมูล", type=["csv", "xlsx", "xls"], help="รองรับ CSV และ Excel")
    if uploaded_file is not None:
        # Check if it's a new file
        if uploaded_file.name != st.session_state.uploaded_file_name:
            uploaded_df = load_uploaded_data(uploaded_file)
            st.success(f"✅ โหลดไฟล์สำเร็จ: {uploaded_file.name}")
            if uploaded_df is not None and not uploaded_df.empty:
                normalized_df = normalize_sales_dataframe(uploaded_df)
                st.session_state.sales_df = normalized_df
                st.session_state.uploaded_file_name = uploaded_file.name
                st.success("✅ ใช้ข้อมูลจากไฟล์ที่อัปโหลด")
                st.rerun()
        else:
            st.info(f"📁 ไฟล์ที่เลือก: {uploaded_file.name}")
    else:
        st.info("ℹ️ ไม่มีไฟล์ - กำลังใช้ข้อมูลตัวอย่าง")
        st.session_state.uploaded_file_name = None

    sales_df = normalize_sales_dataframe(st.session_state.sales_df)

    if "date" in sales_df.columns:
        sales_df["date"] = pd.to_datetime(sales_df["date"], errors="coerce")
        sales_df = sales_df.dropna(subset=["date"]).copy()

    for col in ["revenue", "profit", "quantity", "unit_price", "cost"]:
        if col in sales_df.columns:
            sales_df[col] = pd.to_numeric(sales_df[col], errors="coerce")

    date_range = st.date_input(
        "ช่วงวันที่",
        value=(sales_df["date"].min().date() if "date" in sales_df.columns and not sales_df.empty else pd.Timestamp.today().date(),
               sales_df["date"].max().date() if "date" in sales_df.columns and not sales_df.empty else pd.Timestamp.today().date()),
        min_value=sales_df["date"].min().date() if "date" in sales_df.columns and not sales_df.empty else pd.Timestamp.today().date(),
        max_value=sales_df["date"].max().date() if "date" in sales_df.columns and not sales_df.empty else pd.Timestamp.today().date(),
    )

    if isinstance(date_range, tuple) and len(date_range) == 2:
        start_date, end_date = date_range
        if "date" in sales_df.columns:
            sales_df = sales_df[(sales_df["date"] >= pd.Timestamp(start_date)) & (sales_df["date"] <= pd.Timestamp(end_date))]

summary_df = sales_df.copy()

if summary_df.empty:
    st.warning("ไม่มีข้อมูลในช่วงเวลาที่เลือก กรุณาเปลี่ยนช่วงเวลา หรืออัปโหลดไฟล์ใหม่")
    st.stop()

if "date" in summary_df.columns:
    summary_df["date"] = pd.to_datetime(summary_df["date"], errors="coerce")
    summary_df = summary_df.dropna(subset=["date"]).copy()
    agg_dict = {}
    if "revenue" in summary_df.columns:
        agg_dict["revenue"] = "sum"
    if "profit" in summary_df.columns:
        agg_dict["profit"] = "sum"
    if "quantity" in summary_df.columns:
        agg_dict["quantity"] = "sum"
    if agg_dict:
        monthly = summary_df.set_index("date").resample("ME").agg(agg_dict)
    else:
        monthly = summary_df.set_index("date").resample("ME").size().to_frame(name="count")
    monthly = monthly.reset_index()
    monthly["month_name"] = monthly["date"].dt.strftime("%b %Y")
else:
    st.warning("ไฟล์ที่อัปโหลดไม่มีคอลัมน์วันที่ 'date' จึงใช้ลำดับแถวเป็นจุดเวลาในการแสดงกราฟแบบภาพรวม")
    fallback_rows = max(len(summary_df), 1)
    daily_index = pd.date_range(end=pd.Timestamp.today(), periods=fallback_rows, freq="D")
    revenue_vals = pd.to_numeric(summary_df["revenue"], errors="coerce").fillna(0).tolist() if "revenue" in summary_df.columns else [0] * fallback_rows
    profit_vals = pd.to_numeric(summary_df["profit"], errors="coerce").fillna(0).tolist() if "profit" in summary_df.columns else [0] * fallback_rows
    quantity_vals = pd.to_numeric(summary_df["quantity"], errors="coerce").fillna(0).tolist() if "quantity" in summary_df.columns else [0] * fallback_rows
    monthly = pd.DataFrame({
        "date": daily_index,
        "revenue": revenue_vals[:fallback_rows],
        "profit": profit_vals[:fallback_rows],
        "quantity": quantity_vals[:fallback_rows],
    })
    monthly["month_name"] = monthly["date"].dt.strftime("%b %Y")

kpis = {
    "Revenue": float(summary_df["revenue"].sum()) if "revenue" in summary_df.columns else 0,
    "Profit": float(summary_df["profit"].sum()) if "profit" in summary_df.columns else 0,
    "Orders": int(len(summary_df)),
    "Units Sold": int(summary_df["quantity"].sum()) if "quantity" in summary_df.columns else 0,
}

metric_cols = st.columns(4)
metric_cols[0].metric("ยอดขายรวม", f"{kpis['Revenue']:,.0f} บาท" if kpis['Revenue'] > 0 else "N/A")
metric_cols[1].metric("กำไรรวม", f"{kpis['Profit']:,.0f} บาท" if kpis['Profit'] > 0 else "N/A")
metric_cols[2].metric("จำนวนรายการ", f"{kpis['Orders']:,}")
metric_cols[3].metric("จำนวนสินค้า", f"{kpis['Units Sold']:,}" if kpis['Units Sold'] > 0 else "N/A")

sales_tab, customer_tab, stock_tab, data_tab = st.tabs(["ภาพรวมยอดขาย", "ลูกค้า", "สต็อก", "ข้อมูลดิบ"])

with sales_tab:
    chart_col1, chart_col2 = st.columns(2)

    if "revenue" in monthly.columns:
        revenue_chart = px.line(
            monthly,
            x="month_name",
            y="revenue",
            markers=True,
            title="ยอดขายรายเดือน",
            color_discrete_sequence=["#4C78A8"],
        )
        chart_col1.plotly_chart(revenue_chart, width="stretch")
    else:
        chart_col1.info("ไม่มีข้อมูลยอดขาย")

    region_chart = summary_df.groupby("region", as_index=False)["revenue"].sum() if "region" in summary_df.columns and "revenue" in summary_df.columns else pd.DataFrame(columns=["region", "revenue"])
    if not region_chart.empty:
        region_chart = px.bar(region_chart, x="region", y="revenue", title="ยอดขายตามภูมิภาค", color="region")
        chart_col2.plotly_chart(region_chart, width="stretch")
    else:
        chart_col2.info("ไม่มีข้อมูลภูมิภาค หรือ ยอดขาย")

    colA, colB = st.columns(2)
    if "product" in summary_df.columns and "revenue" in summary_df.columns:
        top_products = summary_df.groupby("product", as_index=False)["revenue"].sum().sort_values("revenue", ascending=False).head(8)
        if not top_products.empty:
            product_chart = px.bar(top_products, x="revenue", y="product", orientation="h", title="สินค้า top seller", color="revenue")
            colA.plotly_chart(product_chart, width="stretch")
        else:
            colA.info("ไม่มีข้อมูลสินค้า")
    else:
        colA.info("ไม่มีข้อมูลสินค้า หรือ ยอดขาย")

    channel_data = summary_df.groupby("channel", as_index=False)["revenue"].sum() if "channel" in summary_df.columns and "revenue" in summary_df.columns else pd.DataFrame(columns=["channel", "revenue"])
    if not channel_data.empty:
        channel_chart = px.pie(channel_data, names="channel", values="revenue", title="ยอดขายตามช่องทาง")
        colB.plotly_chart(channel_chart, width="stretch")
    else:
        colB.info("ไม่มีข้อมูลช่องทาง หรือ ยอดขาย")

with customer_tab:
    st.subheader("ข้อมูลลูกค้า")
    if not customer_df.empty:
        st.dataframe(customer_df, width="stretch")
    else:
        st.info("ไม่มีข้อมูลลูกค้า")

    if "customer" in summary_df.columns and "revenue" in summary_df.columns:
        customer_sales = summary_df.groupby("customer", as_index=False)["revenue"].sum().sort_values("revenue", ascending=False)
        if not customer_sales.empty:
            st.plotly_chart(px.bar(customer_sales.head(10), x="customer", y="revenue", title="ยอดขายรายลูกค้า"), width="stretch")
    else:
        st.info("ไม่มีข้อมูลลูกค้า หรือ ยอดขาย")

with stock_tab:
    st.subheader("ภาพรวมสต็อกสินค้า")
    if not inventory_df.empty:
        stock_data = inventory_df.copy()
        stock_data["status"] = np.where(stock_data["stock_qty"] <= stock_data["reorder_point"], "Low stock", "Healthy")
        st.dataframe(stock_data, width="stretch")

        low_stock = stock_data[stock_data["status"] == "Low stock"]
        if low_stock.empty:
            st.success("สินค้าทั้งหมดอยู่ในระดับสต็อกที่ปลอดภัย")
        else:
            st.warning(f"มีสินค้า low stock {len(low_stock)} รายการ")
            st.dataframe(low_stock[["product", "stock_qty", "reorder_point", "warehouse", "status"]], width="stretch")

        stock_chart = px.bar(stock_data, x="product", y="stock_qty", color="status", title="สต็อกสินค้า")
        st.plotly_chart(stock_chart, width="stretch")
    else:
        st.info("ไม่มีข้อมูลสต็อกสินค้า")

with data_tab:
    st.subheader("ตารางข้อมูลยอดขาย")
    st.dataframe(summary_df.head(200), width="stretch")

    with st.expander("สถิติพื้นฐาน"):
        numeric_cols = summary_df.select_dtypes(include="number").columns.tolist()
        if numeric_cols:
            st.dataframe(summary_df[numeric_cols].describe().T, width="stretch")
        else:
            st.info("ไม่มีคอลัมน์ตัวเลขสำหรับสถิติเบื้องต้น")

    with st.expander("คอลัมน์ข้อมูลทั้งหมด"):
        st.write(summary_df.columns.tolist())

st.caption("Dashboard นี้ออกแบบสำหรับรายงานการขาย ลูกค้า สต็อก และข้อมูลประวัติ/สถิติโดยรวม พร้อมรองรับไฟล์ข้อมูลจริงจาก CSV/Excel")
