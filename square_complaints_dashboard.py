import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import snowflake.connector
from datetime import datetime, timedelta
import calendar
import numpy as np

# Page configuration
st.set_page_config(
    page_title="Square Complaints Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .insight-box {
        background-color: #e8f4fd;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #17a2b8;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Snowflake connection function
@st.cache_resource
def get_snowflake_connection():
    """Initialize Snowflake connection"""
    try:
        # Show connection attempt
        st.info("Attempting to connect to Snowflake...")
        
        # Configure connection parameters from secrets
        connection_params = {
            "user": st.secrets["snowflake"]["user"],
            "account": st.secrets["snowflake"]["account"],
            "warehouse": st.secrets["snowflake"]["warehouse"],
            "database": "FIVETRAN",
            "schema": "APP_SUPPORT"
        }
        
        # Add role if specified
        if "role" in st.secrets["snowflake"]:
            connection_params["role"] = st.secrets["snowflake"]["role"]
        
        # For cloud deployment, we need to handle authentication differently
        # Try password authentication first, then fall back to other methods
        if "password" in st.secrets["snowflake"]:
            connection_params["password"] = st.secrets["snowflake"]["password"]
        elif "authenticator" in st.secrets["snowflake"]:
            auth = st.secrets["snowflake"]["authenticator"]
            if auth != "externalbrowser":  # externalbrowser won't work in cloud
                connection_params["authenticator"] = auth
            else:
                st.error("External browser authentication is not supported in Streamlit Cloud. Please use password authentication or contact your Snowflake admin.")
                return None
        
        conn = snowflake.connector.connect(**connection_params)
        st.success("Successfully connected to Snowflake!")
        return conn
    except Exception as e:
        st.error(f"Failed to connect to Snowflake: {str(e)}")
        st.error("Please check your Snowflake credentials in the secrets configuration.")
        st.info("For Streamlit Cloud deployment, you may need to use password authentication instead of external browser authentication.")
        return None

# Data loading functions
@st.cache_data(ttl=3600)  # Cache for 1 hour
def load_complaints_data(start_date, end_date, countries=None):
    """Load complaints data from Snowflake"""
    
    # Base query with all business rules
    base_query = """
    SELECT 
        COALESCE(COUNTRY_C, 'Unknown') as country,
        COALESCE(COMPLAINT_SEVERITY_C, 'Unknown') as tier,
        PRODUCT_C as product_tag,
        PRIMARY_ISSUE_ROOT_CAUSE_C as root_cause,
        PRIMARY_COMPLAINT_ISSUE_C as complaint_issue,
        RESULTING_ACTION_C as resulting_action,
        INITIAL_DATE_OF_COMPLAINT_C as complaint_date,
        CLOSED_DATE_C as closed_date,
        1 as complaint_count
    FROM FIVETRAN.APP_SUPPORT.COMPLAINT_C
    WHERE CONSIDERED_TO_BE_A_COMPLAINT_C = 'Yes'
      AND COALESCE(RESULTING_ACTION_C, '') <> 'Incorrectly Flagged Complaint'
      AND BUSINESS_UNIT_C IN ('Seller', 'Seller NA/JP', 'Seller EU/UK', 'Seller AU/ANZ')
      AND INITIAL_DATE_OF_COMPLAINT_C >= '{}'
      AND INITIAL_DATE_OF_COMPLAINT_C <= '{}'
    """.format(start_date, end_date)
    
    # Add country filter if specified
    if countries and len(countries) > 0:
        country_list = "', '".join(countries)
        base_query += f" AND COUNTRY_C IN ('{country_list}')"
    
    try:
        conn = get_snowflake_connection()
        if conn is None:
            return pd.DataFrame()
        
        df = pd.read_sql(base_query, conn)
        conn.close()
        
        # Convert dates
        df['complaint_date'] = pd.to_datetime(df['complaint_date'])
        df['closed_date'] = pd.to_datetime(df['closed_date'])
        
        return df
    except Exception as e:
        st.error(f"Error loading data: {str(e)}")
        return pd.DataFrame()

def get_mom_comparison_data(current_month_start, current_month_end):
    """Get month-over-month comparison data"""
    
    # Calculate previous month dates
    prev_month_end = current_month_start - timedelta(days=1)
    prev_month_start = prev_month_end.replace(day=1)
    
    # Load current and previous month data
    current_data = load_complaints_data(current_month_start, current_month_end)
    previous_data = load_complaints_data(prev_month_start, prev_month_end)
    
    if current_data.empty or previous_data.empty:
        return pd.DataFrame(), pd.DataFrame()
    
    # Aggregate by country and tier
    current_agg = current_data.groupby(['country', 'tier']).size().reset_index(name='current_complaints')
    previous_agg = previous_data.groupby(['country', 'tier']).size().reset_index(name='previous_complaints')
    
    # Merge and calculate MoM change
    comparison = pd.merge(current_agg, previous_agg, on=['country', 'tier'], how='outer').fillna(0)
    comparison['mom_change'] = np.where(
        comparison['previous_complaints'] == 0,
        999.9,  # Large number for new complaints
        ((comparison['current_complaints'] - comparison['previous_complaints']) / comparison['previous_complaints'] * 100)
    )
    
    return current_data, comparison

def calculate_top_drivers(df, category_col, top_n=10):
    """Calculate top drivers with percentages"""
    if df.empty:
        return pd.DataFrame()
    
    # Remove null values and calculate counts
    driver_counts = df[df[category_col].notna()][category_col].value_counts().head(top_n)
    total_complaints = len(df[df[category_col].notna()])
    
    # Create DataFrame with percentages
    drivers_df = pd.DataFrame({
        'driver': driver_counts.index,
        'count': driver_counts.values,
        'percentage': (driver_counts.values / total_complaints * 100).round(1)
    })
    
    return drivers_df

# Main dashboard
def main():
    # Header
    st.markdown('<h1 class="main-header">📊 Square Complaints Dashboard</h1>', unsafe_allow_html=True)
    
    # Sidebar for filters
    st.sidebar.header("🔍 Filters")
    
    # Date range selector
    st.sidebar.subheader("Date Range")
    
    # Default to last completed calendar month
    today = datetime.now()
    last_month = today.replace(day=1) - timedelta(days=1)
    default_start = last_month.replace(day=1)
    default_end = last_month
    
    date_range = st.sidebar.date_input(
        "Select Date Range",
        value=(default_start, default_end),
        max_value=today
    )
    
    if len(date_range) == 2:
        start_date, end_date = date_range
    else:
        start_date = end_date = date_range[0]
    
    # Country selector
    st.sidebar.subheader("Country Filter")
    available_countries = ['US', 'CA', 'JP', 'AU', 'GB', 'ES', 'FR', 'IE', 'NZ', 'IT']
    
    country_option = st.sidebar.selectbox(
        "Select View",
        options=['Global (All Countries)', 'Specific Countries'],
        index=0
    )
    
    selected_countries = None
    if country_option == 'Specific Countries':
        selected_countries = st.sidebar.multiselect(
            "Choose Countries",
            options=available_countries,
            default=['US']
        )
    
    # Load data
    with st.spinner("Loading complaints data..."):
        df = load_complaints_data(start_date, end_date, selected_countries)
    
    if df.empty:
        st.error("No data available for the selected filters. Please adjust your date range or country selection.")
        return
    
    # Main metrics section
    st.header("📈 Key Metrics")
    
    col1, col2, col3, col4 = st.columns(4)
    
    total_complaints = len(df)
    unique_countries = df['country'].nunique()
    avg_daily_complaints = total_complaints / max(1, (end_date - start_date).days + 1)
    
    with col1:
        st.metric("Total Complaints", f"{total_complaints:,}")
    
    with col2:
        st.metric("Countries", unique_countries)
    
    with col3:
        st.metric("Daily Average", f"{avg_daily_complaints:.1f}")
    
    with col4:
        closed_complaints = df['closed_date'].notna().sum()
        st.metric("Closed Complaints", f"{closed_complaints:,}")
    
    # Month-over-Month Analysis (if viewing single month)
    if (end_date - start_date).days <= 31:
        st.header("📊 Month-over-Month Analysis")
        
        current_data, mom_comparison = get_mom_comparison_data(start_date, end_date)
        
        if not mom_comparison.empty:
            # Country-level MoM changes
            country_mom = mom_comparison.groupby('country').agg({
                'current_complaints': 'sum',
                'previous_complaints': 'sum'
            }).reset_index()
            
            country_mom['mom_change'] = np.where(
                country_mom['previous_complaints'] == 0,
                999.9,
                ((country_mom['current_complaints'] - country_mom['previous_complaints']) / 
                 country_mom['previous_complaints'] * 100)
            )
            
            # Sort by current complaints
            country_mom = country_mom.sort_values('current_complaints', ascending=False)
            
            # Create MoM chart
            fig_mom = px.bar(
                country_mom.head(10), 
                x='country', 
                y='current_complaints',
                title=f"Complaints by Country - {start_date.strftime('%B %Y')}",
                labels={'current_complaints': 'Complaints', 'country': 'Country'}
            )
            
            # Add MoM change annotations
            for i, row in country_mom.head(10).iterrows():
                change = row['mom_change']
                color = 'green' if change < 0 else 'red'
                symbol = '↓' if change < 0 else '↑'
                fig_mom.add_annotation(
                    x=row['country'],
                    y=row['current_complaints'],
                    text=f"{symbol}{abs(change):.1f}%",
                    showarrow=False,
                    font=dict(color=color, size=12),
                    yshift=10
                )
            
            st.plotly_chart(fig_mom, use_container_width=True)
    
    # Tier Analysis
    st.header("🎯 Complaints by Tier")
    
    tier_data = df.groupby('tier').size().reset_index(name='count')
    tier_data['percentage'] = (tier_data['count'] / tier_data['count'].sum() * 100).round(1)
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Tier pie chart
        fig_pie = px.pie(
            tier_data, 
            values='count', 
            names='tier',
            title="Distribution by Complaint Tier"
        )
        st.plotly_chart(fig_pie, use_container_width=True)
    
    with col2:
        # Tier bar chart with percentages
        fig_bar = px.bar(
            tier_data.sort_values('count', ascending=False),
            x='tier',
            y='count',
            title="Complaint Volume by Tier",
            text='percentage'
        )
        fig_bar.update_traces(texttemplate='%{text}%', textposition='outside')
        st.plotly_chart(fig_bar, use_container_width=True)
    
    # Top Drivers Analysis
    st.header("🔍 Top Complaint Drivers")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.subheader("Top Product Tags")
        product_drivers = calculate_top_drivers(df, 'product_tag', 10)
        if not product_drivers.empty:
            for _, row in product_drivers.iterrows():
                st.write(f"**{row['driver']}**: {row['count']:,} ({row['percentage']:.1f}%)")
        else:
            st.write("No product tag data available")
    
    with col2:
        st.subheader("Top Root Causes")
        root_cause_drivers = calculate_top_drivers(df, 'root_cause', 10)
        if not root_cause_drivers.empty:
            for _, row in root_cause_drivers.iterrows():
                st.write(f"**{row['driver']}**: {row['count']:,} ({row['percentage']:.1f}%)")
        else:
            st.write("No root cause data available")
    
    with col3:
        st.subheader("Top Complaint Issues")
        issue_drivers = calculate_top_drivers(df, 'complaint_issue', 10)
        if not issue_drivers.empty:
            for _, row in issue_drivers.iterrows():
                st.write(f"**{row['driver']}**: {row['count']:,} ({row['percentage']:.1f}%)")
        else:
            st.write("No complaint issue data available")
    
    # Time Series Analysis
    st.header("📅 Trends Over Time")
    
    # Daily trend
    daily_trend = df.groupby(df['complaint_date'].dt.date).size().reset_index(name='complaints')
    daily_trend['complaint_date'] = pd.to_datetime(daily_trend['complaint_date'])
    
    fig_trend = px.line(
        daily_trend,
        x='complaint_date',
        y='complaints',
        title="Daily Complaint Volume",
        labels={'complaint_date': 'Date', 'complaints': 'Number of Complaints'}
    )
    st.plotly_chart(fig_trend, use_container_width=True)
    
    # Executive Summary
    st.header("📋 Executive Summary")
    
    # Calculate key insights
    total_current = len(df)
    top_country = df['country'].value_counts().index[0] if not df.empty else "N/A"
    top_country_count = df['country'].value_counts().iloc[0] if not df.empty else 0
    top_tier = df['tier'].value_counts().index[0] if not df.empty else "N/A"
    
    summary_text = f"""
    **Period**: {start_date.strftime('%B %d, %Y')} to {end_date.strftime('%B %d, %Y')}
    
    **Key Highlights**:
    - **Total Complaints**: {total_current:,} complaints received
    - **Top Country**: {top_country} ({top_country_count:,} complaints, {(top_country_count/total_current*100):.1f}% of total)
    - **Most Common Tier**: {top_tier}
    - **Countries Active**: {df['country'].nunique()} countries with complaint activity
    """
    
    if not product_drivers.empty:
        top_product = product_drivers.iloc[0]
        summary_text += f"\n- **Top Product Issue**: {top_product['driver']} ({top_product['count']:,} complaints, {top_product['percentage']:.1f}%)"
    
    if not root_cause_drivers.empty:
        top_root_cause = root_cause_drivers.iloc[0]
        summary_text += f"\n- **Top Root Cause**: {top_root_cause['driver']} ({top_root_cause['count']:,} complaints, {top_root_cause['percentage']:.1f}%)"
    
    st.markdown(f'<div class="insight-box">{summary_text}</div>', unsafe_allow_html=True)
    
    # Data Export
    st.header("📥 Data Export")
    
    if st.button("Generate CSV Export"):
        # Prepare export data
        export_df = df.copy()
        export_df['complaint_date'] = export_df['complaint_date'].dt.date
        export_df['closed_date'] = export_df['closed_date'].dt.date
        
        csv = export_df.to_csv(index=False)
        
        st.download_button(
            label="Download Complaints Data as CSV",
            data=csv,
            file_name=f"square_complaints_{start_date.strftime('%Y%m%d')}_{end_date.strftime('%Y%m%d')}.csv",
            mime="text/csv"
        )
    
    # Footer
    st.markdown("---")
    st.markdown("*Dashboard built with Streamlit | Data source: FIVETRAN.APP_SUPPORT.COMPLAINT_C*")

if __name__ == "__main__":
    main()
