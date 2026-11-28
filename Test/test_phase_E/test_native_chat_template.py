import json
import pytest
from Evaluation.chat_template import read_native_template


def test_native_template_formats_preserve_bytes(tmp_path):
    text="{{ messages[0].content }}\n  "
    j=tmp_path/'chat_template.jinja';j.write_text(text)
    c=tmp_path/'tokenizer_config.json';c.write_text(json.dumps({'chat_template':text}))
    assert read_native_template(j)==read_native_template(c)==text


@pytest.mark.parametrize('name,content', [('chat_template.jinja','  '),('tokenizer_config.json','{}'),('tokenizer_config.json','{"chat_template": []}'),('template.txt','test')])
def test_missing_or_unsupported_template_rejected(tmp_path,name,content):
    path=tmp_path/name;path.write_text(content)
    with pytest.raises(ValueError):read_native_template(path)


def test_actual_transformers_native_template_render(tmp_path):
    pytest.importorskip('transformers')
    from transformers import PreTrainedTokenizerFast
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    path=tmp_path/'chat_template.jinja';path.write_text('{% for message in messages %}{{ message.role }} {{ message.content }} {% endfor %}{% if add_generation_prompt %}assistant {% endif %}')
    backend=Tokenizer(WordLevel({'[UNK]':0,'system':1,'user':2,'assistant':3,'hello':4,'world':5},unk_token='[UNK]'));backend.pre_tokenizer=Whitespace()
    t=PreTrainedTokenizerFast(tokenizer_object=backend,unk_token='[UNK]',chat_template=read_native_template(path))
    messages=[{'role':'system','content':'hello'},{'role':'user','content':'world'}]
    assert t.apply_chat_template(messages,tokenize=True,add_generation_prompt=True)==[1,4,2,5,3]
