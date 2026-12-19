"""ata.py -- associated token account of (wallet, mint); uses the validated helpers of idea26_lib.py."""
import sys; sys.path.insert(0, "."); import idea26_lib as I
def ata(wallet, mint, t22): return I.ata(wallet, mint, "TokenzQdBNbLqP5VEhdkAS6EPFLC1PHnBqCXEpPxuEb" if t22 else "TokenkegQfeZyiNwAJbNbGKPFXCWuBvf9Ss623VQ5DA")
