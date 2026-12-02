"""Explicit qualified M6.6.1 data selection; no production pointer mutation."""
import json
from pathlib import Path
from training.m661_resources import ROOT,checked
from training.m661_corpus import M661Corpus
from training.m661_sampler_v2 import ScheduledM661ProfileCorpus
from training.m63_corpus import M63Corpus

DEFAULT=ROOT/'configs/m6_6_1/training_data_v1.json'


def selection(path=DEFAULT):
    path=Path(path).absolute()
    if path.resolve()!=path or not path.is_relative_to(ROOT/'configs/m6_6_1'):raise ValueError('Explicit M661 selection config required')
    config=json.loads(path.read_text())
    if(config.get('kind')!='alice.m661.training-data-selection.v1'or config.get('model_training_started')is not False
            or config.get('cross_document_packing')is not False):raise ValueError('Data selection contract differs')
    checked(config['corpus_manifest']);checked(config['validation_manifest'])
    if set(config['profiles'])!={'A','B'}:raise ValueError('Both qualified profile identities required')
    for entry in config['profiles'].values():checked(entry['manifest'])
    return config


def open_training_data(profile='B',path=DEFAULT):
    config=selection(path)
    if profile not in config['profiles']:raise ValueError('Unknown training profile')
    return ScheduledM661ProfileCorpus(M661Corpus(checked(config['corpus_manifest'])),checked(config['profiles'][profile]['manifest']))


def open_training_stream(batch_size,profile='B',path=DEFAULT):
    if type(batch_size)is not int or batch_size<1:raise ValueError('Positive batch size required')
    from training.m51_engine import TargetStream
    return TargetStream(open_training_data(profile,path),batch_size)


def open_validation_data(path=DEFAULT):return M63Corpus(checked(selection(path)['validation_manifest']),split='validation')
