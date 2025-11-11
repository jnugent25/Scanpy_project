import argparse
import pandas as pd
import scanpy as sc
from scipy import sparse
import os
import sys

def convert_csv_to_h5ad(input_file, output_file, chunk_size=5000, transpose=False):
    print(f"📂 Input: {input_file}")
    print(f"💾 Output: {output_file}")
    print(f"⚙️  Settings: Chunksize={chunk_size}, Transpose={transpose}")
    print("-" * 40)

    sparse_chunks = []
    row_names = []   # Accumulates the index (rows)
    col_names = None # Captures the header (columns)

    # Check file existence
    if not os.path.exists(input_file):
        print(f"❌ Error: File '{input_file}' not found.")
        sys.exit(1)

    print("🚀 Starting chunked read...")
    
    try:
        # Read CSV in chunks
        # index_col=0 assumes the first column is the label (Barcode or Gene Name)
        with pd.read_csv(input_file, chunksize=chunk_size, index_col=0) as reader:
            for i, chunk in enumerate(reader):
                
                # Feedback every 10 chunks
                if i % 10 == 0:
                    print(f"   Processing chunk {i} ({i*chunk_size} rows processed)...")

                # 1. Capture Column Names (only once)
                if col_names is None:
                    col_names = chunk.columns

                # 2. Capture Row Names (accumulate)
                row_names.extend(chunk.index)

                # 3. Convert to Sparse Matrix (Float32)
                # This drops zeros immediately to save RAM
                chunk_sparse = sparse.csr_matrix(chunk.values.astype('float32'))
                sparse_chunks.append(chunk_sparse)

        print("🧩 Stacking chunks into final matrix...")
        X = sparse.vstack(sparse_chunks)

        print("📦 Creating AnnData object...")
        # Create initial AnnData (X, obs=Rows, var=Cols)
        adata = sc.AnnData(X=X)
        adata.obs_names = row_names
        adata.var_names = col_names

        # Handle Orientation
        if transpose:
            print("🔄 Transposing data (Switching Cells/Genes)...")
            adata = adata.T

        print(f"💾 Saving to {output_file}...")
        # compression='gzip' saves disk space
        adata.write(output_file, compression='gzip') 

        print("-" * 40)
        print(f"✅ Success! Final shape: {adata.shape}")
        print(f"   File saved at: {output_file}")

    except Exception as e:
        print(f"\n❌ Critical Error: {e}")
        sys.exit(1)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Convert massive dense CSV/TXT files to sparse AnnData (.h5ad) without crashing RAM."
    )
    
    # Arguments
    parser.add_argument("input", help="Path to the input .txt or .csv file")
    parser.add_argument("output", help="Path where the .h5ad file will be saved")
    parser.add_argument(
        "--chunksize", 
        type=int, 
        default=5000, 
        help="Number of rows to process at a time (default: 5000)"
    )
    parser.add_argument(
        "--transpose", "-t", 
        action="store_true", 
        help="Use this flag if your text file has GENES as rows and CELLS as columns."
    )

    args = parser.parse_args()

    convert_csv_to_h5ad(args.input, args.output, args.chunksize, args.transpose)
