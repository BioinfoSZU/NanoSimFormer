import torch.utils.data
import numpy as np
import os


class SimulationDataset(torch.utils.data.Dataset):
    def __init__(self, dataset_dir):
        super().__init__()
        signals_path = os.path.join(dataset_dir, 'signal.npy')
        seqs_npy_path = os.path.join(dataset_dir, 'sequence.npy')
        seqs_len_npy_path = os.path.join(dataset_dir, 'sequence_length.npy')
        dwells_path = os.path.join(dataset_dir, 'dwells.npy')

        if os.path.exists(signals_path) and os.path.exists(seqs_npy_path) and os.path.exists(seqs_len_npy_path) and os.path.exists(dwells_path):
            self.signals = np.load(signals_path, mmap_mode='r')
            self.seqs = np.load(seqs_npy_path, mmap_mode='r')
            self.seqs_len = np.load(seqs_len_npy_path, mmap_mode='r')
            self.dwells = np.load(dwells_path, mmap_mode='r')
            self.read_count = len(self.signals)
        else:
            print(f'{dataset_dir} without chunks file')

    def __len__(self):
        return self.read_count

    def __getitem__(self, i):
        seqs = np.copy(self.seqs[i])
        seqs[seqs == 0] = 1
        seqs_len = np.copy(self.seqs_len[i])
        return (
            self.signals[i].astype(np.float32),
            seqs.astype(np.int64),
            seqs_len.astype(np.int64),
            self.dwells[i].astype(np.int64),
        )

