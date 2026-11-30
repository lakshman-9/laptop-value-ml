$ErrorActionPreference = 'Stop'
$localPython = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
$sharedPython = 'D:\Development\SocialSentimentRNNBERT\.venv\Scripts\python.exe'
if (Test-Path -LiteralPath $localPython) {
    $python = $localPython
} elseif (Test-Path -LiteralPath $sharedPython) {
    $python = $sharedPython
} else {
    $python = (Get-Command python -ErrorAction Stop).Source
}
& $python -m streamlit run (Join-Path $PSScriptRoot 'app.py') --server.address 127.0.0.1 --server.port 8507
