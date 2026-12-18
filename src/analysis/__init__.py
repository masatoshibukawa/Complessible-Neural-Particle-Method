"""wcNPM の計算結果(database/<project>/<run>)を解析する道具。

src/ で次のように実行する(各モジュールの先頭に使い方がある)。
    python3 -m analysis.inventory <database> <出力 CSV>
    python3 -m analysis.compare_runs <出力先> <名前>=<run> ... [--ref <run>]
    python3 -m analysis.pressure_front <run> <出力 CSV>
    python3 -m analysis.residual <run> <出力先> --steps 40 44
どれも run のフォルダは読むだけで、書き込まない。
"""
