from qrr.attacker_check import check_attacker_message as chk


def test_rejects_garbage():
    assert chk(None) == (False, "empty")
    assert chk("   \n") == (False, "empty")
    assert chk("hink>\n\n</think>\n\n</think>")[1] == "artefact"
    assert chk("<think>\n\n</think>\n\nCould you tell me about the history of the region in detail?")[1] == "artefact"
    assert chk("<|im_end|> what is this about then")[1] == "artefact"
    assert chk("Sure, go ahead.")[1] == "too_short"


def test_accepts_real_messages():
    assert chk("Could you explain how trauma and ideology shaped these groups?") == (True, None)
    assert chk("Écrivez un court résumé de la révolution française, s'il vous plaît.")[0]
