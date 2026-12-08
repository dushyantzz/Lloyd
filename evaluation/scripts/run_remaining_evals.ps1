Set-Location 'c:\Users\Shubham\Desktop\Lloyd'
$env:PYTHONWARNINGS = 'ignore'
python repair_sift_pq.py 1> eval_repair.log 2>&1
python -m evaluation.vector_search.table2_indexing_time --dataset glove-200-angular --max-points 50000 1> eval_table2_glove.log 2>&1
python -m evaluation.vector_search.table2_indexing_time --dataset sift-128-euclidean --max-points 50000 1> eval_table2_sift.log 2>&1
python -m evaluation.vector_search.run_dbpedia 1> eval_dbpedia.log 2>&1
'DONE_ALL' | Out-File -Encoding utf8 eval_runs_done.txt