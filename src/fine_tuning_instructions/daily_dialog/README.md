---
dataset_info:
  features:
  - name: dialog
    sequence: string
  - name: act
    sequence:
      class_label:
        names:
          '0': __dummy__
          '1': inform
          '2': question
          '3': directive
          '4': commissive
  - name: emotion
    sequence:
      class_label:
        names:
          '0': no emotion
          '1': anger
          '2': disgust
          '3': fear
          '4': happiness
          '5': sadness
          '6': surprise
  splits:
  - name: train
    num_bytes: 7296683
    num_examples: 11118
  - name: validation
    num_bytes: 673927
    num_examples: 1000
  - name: test
    num_bytes: 655828
    num_examples: 1000
  download_size: 0
  dataset_size: 8626438
---
# Dataset Card for "daily_dialog"

[More Information needed](https://github.com/huggingface/datasets/blob/main/CONTRIBUTING.md#how-to-contribute-to-the-dataset-cards)