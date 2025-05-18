import requests
import pandas as pd
import json
from datetime import datetime
import time
import os

class CafefStockDateFetcher:

    """
    A class to fetch stock data from CafeF for multiple symbols
    """

    def __init__(self):
        self.base_url = "https://cafef.vn/du-lieu/Ajax/PageNew/DataHistory/PriceHistory.ashx"

    def fetch_data(self, symbol, start_date = None, end_date =None, page_size=1000000, max_pages=500):
        """
        Fetch stock data for a given symbol
        
        Parameters:
        -----------
        symbol : str
            Stock symbol (e.g., 'VNINDEX', 'VNM', etc.)
        start_date : str, optional
            Start date in DD/MM/YYYY format
        end_date : str, optional
            End date in DD/MM/YYYY format
        page_size : int, optional
            Number of records per page (default: 100)
        max_pages : int, optional
            Maximum number of pages to fetch (default: 10)
            
        Returns:
        --------
        pandas.DataFrame
            DataFrame containing the stock data
        """

        all_data = []

        for page_index in range(1, max_pages +1):
            params = {
                'Symbol': symbol,
                'StartDate': start_date if start_date else '',
                'EndDate' : end_date if end_date else '',
                'PageIndex': page_index,
                'PageSize' : page_size
            }

            print(f"Fetching page {page_index} for {symbol}")

            try:

                response = requests.get(self.base_url, params=params)
                response.raise_for_status

                data = response.json()

                #Check if data fetch was successful
                if not data.get('Success', False):
                    print(f"Failed to fetch data for {symbol} on page {page_index}")
                    break

                #Extract data records
                records = data.get('Data', {}).get('Data', [])

                if not records:
                    print(f"No more data for {symbol} after page {page_index-1}")
                    break

                all_data.extend(records)

                # Add a small delay to be gentle on the server
                time.sleep(1)

            except Exception as e:
                print(f"Error fetching data for {symbol} on page {page_index}: {str(e)}")
                break

            #Convert to DataFrame and clean up
            if all_data:
                df = pd.DataFrame(all_data)
                return self._process_dataframe(df)
            else:
                return pd.DataFrame()
            

    def _process_dataframe(self, df):
        """
        Process the DataFrame to standardize column names and data types
        """

        #Define column mappings
        column_map = {
            'Ngay': 'date',
            'GiaDongCua': 'close_price',
            'GiaMoCua': 'open_price',
            'GiaCaoNhat': 'high_price',
            'GiaThapNhat': 'low_price',
            'KhoiLuongKhopLenh': 'volume_detail'
        }


        #Select and rename columns
        selected_columns = list(column_map.keys())
        available_columns = [col for col in selected_columns if col in df.columns]

        if not available_columns:
            return df
        
        result_df = df[available_columns].copy()
        result_df = result_df.rename(columns=column_map)

        #Convert date string to datetime
        if 'date' in result_df.columns:
            result_df['date'] = pd.to_datetime(result_df['date'], format='%d/%m/%Y', errors='coerce')
            result_df = result_df.sort_values('date', ascending=False)
        
        return result_df
        
    def fetch_multiple_symbols(self, symbols, start_date=None, end_date=None, page_size=100, max_pages=5):
        """
        Fetch data for multiple symbols and save to CSV files
        
        Parameters:
        -----------
        symbols : list
            List of stock symbols to fetch
        start_date : str, optional
            Start date in DD/MM/YYYY format
        end_date : str, optional
            End date in DD/MM/YYYY format
        page_size : int, optional
            Number of records per page (default: 100)
        max_pages : int, optional
            Maximum number of pages to fetch (default: 5)
        """
        # Create output directory if it doesn't exist
        output_dir = "trainingset"
        os.makedirs(output_dir, exist_ok=True)
        
        for symbol in symbols:
            print(f"\nFetching data for {symbol}...")
            
            df = self.fetch_data(
                symbol=symbol,
                start_date=start_date,
                end_date=end_date,
                page_size=page_size,
                max_pages=max_pages
            )
            
            if not df.empty:
                # Save to CSV
                filename = f"{output_dir}/{symbol}.csv"
                df.to_csv(filename, index=False)
                print(f"Saved {len(df)} records for {symbol} to {filename}")
            else:
                print(f"No data found for {symbol}")


# Example usage
if __name__ == "__main__":
    # Create fetcher instance
    fetcher = CafefStockDateFetcher()
    
    # Define symbols to fetch (add your desired symbols here)
    symbols_to_fetch = ['MWG', 'VRE', 'GEX']
    
    # Fetch data for all symbols
    fetcher.fetch_multiple_symbols(
        symbols=symbols_to_fetch,
        start_date='01/01/2018',  # Optional: specify start date
        end_date='16/03/2025',              # Optional: specify end date
        page_size=1000000,            # Records per page
        max_pages=500               # Number of pages to fetch
    )
    
