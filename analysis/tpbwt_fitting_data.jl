using CSV, DataFrames, IdentityByDescentDispersal, DelimitedFiles, CodecZlib

# Binning scheme
min_span = 0.01 # 1 cM
max_span = 0.05 # 5 cM
bin_width = 0.001 # 0.1 cM

strip_id(s) = parse(Int, replace(String(s), "puebel" => ""))

ibd_blocks = let
    raw = CSV.read("../data/ibd_blocks-TPBWT_short.tsv", DataFrame; delim='\t')
    DataFrame(
        ID1=strip_id.(raw.ID1),
        ID2=strip_id.(raw.ID2),
        span=Float64.(raw.length_M_m1)
    )
end

individual_distances = let
    raw = readdlm(GzipDecompressorStream(open("../data/input_distances_short.txt.gz")), ',', '\n')
    DataFrame(
        ID1=Int.(raw[1, :]),
        ID2=Int.(raw[2, :]),
        distance=Float64.(raw[3, :])
    )
end

bin_edges = (min_span+bin_width):bin_width:max_span
ibd_blocks = ibd_blocks[ibd_blocks.span.>=min_span, :]
ibd_blocks = ibd_blocks[ibd_blocks.span.<=max_span, :]
df_short = preprocess_dataset(ibd_blocks, individual_distances, bin_edges, min_span)

open("short_data_tpbwt.csv.gz", "w") do io
    stream = GzipCompressorStream(io)
    CSV.write(stream, df_short)
    close(stream)
end
