Get-ChildItem -Recurse -Directory -Force -Filter "__pycache__" | ForEach-Object {
    Remove-Item -Recurse -Force $_.FullName
}

Get-ChildItem -Recurse -File -Force -Include "*.pyc","*.pyo" | ForEach-Object {
    Remove-Item -Force $_.FullName
}
