Set-Location 'c:\Users\Shubham\Desktop\Lloyd'
$env:PYTHONWARNINGS = 'ignore'
python -m evaluation.vector_search.run_glove --dataset glove-200-angular 1> eval_glove.log 2>&1
python -m evaluation.vector_search.run_sift --dataset sift-128-euclidean 1> eval_sift.log 2>&1
python -m evaluation.vector_search.run_dbpedia 1> eval_dbpedia.log 2>&1
python -m evaluation.vector_search.table2 --dataset glove-200-angular --max-points 50000 1> eval_table2.log 2>&1
'DONE_ALL' | Out-File -Encoding utf8 eval_runs_done.txt
