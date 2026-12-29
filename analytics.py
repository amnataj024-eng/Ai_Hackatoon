import pandas as pd
import plotly.express as px


def load_data(data_dir="data"):
    orders = pd.read_csv(f"{data_dir}/orders.csv")
    products = pd.read_csv(f"{data_dir}/products.csv")
    reviews = pd.read_csv(f"{data_dir}/reviews.csv")

    before = len(orders)
    orders = orders.drop_duplicates().drop_duplicates(subset=["order_id"], keep="first")
    removed_dups = before - len(orders)

    df = orders.merge(products, on="product_id", how="left")
    df["order_date"] = pd.to_datetime(df["order_date"], errors="coerce")
    df["month"] = df["order_date"].dt.to_period("M").astype(str)
    df["gross_revenue"] = df["units"] * df["price_pkr"]
    df["net_revenue"] = df["gross_revenue"] * (1.0 - df["discount_pct"] / 100.0)

    reviews_enriched = (
        reviews.merge(
            orders[["order_id", "product_id", "city", "status"]],
            on="order_id",
            how="left",
        )
        .merge(
            products[["product_id", "product_name", "category"]],
            on="product_id",
            how="left",
        )
    )
    return df, products, reviews_enriched, removed_dups


def sales_metrics(df, include_all_statuses=True):
    work = df if include_all_statuses else df[df["status"] == "Completed"]

    monthly = (
        work.groupby("month", as_index=False)["net_revenue"]
        .sum()
        .sort_values("month")
    )
    top_products = (
        work.groupby(["product_id", "product_name", "category"], as_index=False)["net_revenue"]
        .sum()
        .sort_values("net_revenue", ascending=False)
    )
    by_city = (
        work.groupby("city", as_index=False)["net_revenue"]
        .sum()
        .sort_values("net_revenue", ascending=False)
    )
    return {
        "net_revenue": float(work["net_revenue"].sum()),
        "orders_count": int(len(work)),
        "avg_discount_pct": float(work["discount_pct"].mean()),
        "monthly": monthly,
        "top_products": top_products,
        "by_city": by_city,
    }


def defect_rates_by_product(reviews_df, products_df):
    if "category" not in reviews_df.columns:
        return pd.DataFrame()
    total = reviews_df.groupby("product_name", as_index=False).size().rename(columns={"size": "total_reviews"})
    defects = (
        reviews_df[reviews_df["category"] == "Product Defect"]
        .groupby("product_name", as_index=False)
        .size()
        .rename(columns={"size": "defect_reviews"})
    )
    out = products_df[["product_name", "category"]].merge(total, on="product_name", how="left").merge(
        defects, on="product_name", how="left"
    )
    out[["total_reviews", "defect_reviews"]] = out[["total_reviews", "defect_reviews"]].fillna(0)
    out["defect_rate_pct"] = (
        (out["defect_reviews"] / out["total_reviews"].replace(0, pd.NA)) * 100
    ).fillna(0).round(2)
    return out.sort_values(["defect_reviews", "defect_rate_pct"], ascending=False)


def build_charts(df, reviews_df, products_df, include_all_statuses=True):
    m = sales_metrics(df, include_all_statuses=include_all_statuses)
    fig_monthly = px.line(
        m["monthly"], x="month", y="net_revenue", markers=True, title="Monthly Net Revenue (PKR)"
    )
    fig_top = px.bar(
        m["top_products"], x="product_name", y="net_revenue", color="category",
        title="Net Revenue by Product (PKR)"
    )
    fig_city = px.bar(
        m["by_city"], x="city", y="net_revenue", title="Net Revenue by City (PKR)"
    )

    fig_cat = None
    fig_defect = None
    if "category" in reviews_df.columns:
        counts = reviews_df["category"].value_counts().reset_index()
        counts.columns = ["category", "count"]
        fig_cat = px.pie(counts, names="category", values="count", title="Review Categories")

        rates = defect_rates_by_product(reviews_df, products_df)
        fig_defect = px.bar(
            rates, x="product_name", y="defect_rate_pct",
            hover_data=["defect_reviews", "total_reviews"],
            title="Defect Complaint Rate by Product (%)"
        )
    return fig_monthly, fig_top, fig_city, fig_cat, fig_defect